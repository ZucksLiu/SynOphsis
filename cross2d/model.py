"""SynOphsis for sets of co-registered 2D images: any subset of the images conditions the generation of the others.

Each image of a set becomes 256 tokens, and the sets are concatenated into one sequence:

    tokens_i = x_embedder_2d(latent_i) + pos_embed_spatial + token_type_embed(2D)
               + paired_2d_modality_embed(modality_i) + observed_type_embed(condition or target)
               + meta_gate * y_embedder(metadata_i)

Conditions enter as clean latents and targets as noised ones; the global conditioning is the timestep plus the "dropped"
metadata, and there is no text. Images are unordered (they share the 2D spatial position embedding), so a set can hold any
number of images. Images of different sets in a batch are padded and masked out of attention. `meta_gate` starts at 0,
so the pre-trained model is unchanged at the first step.

New metadata labels (a modality, device or manufacturer the pre-trained tables lack) are added as rows copied from an
existing row (`extend_label_tables`). Fine-tuning is full or LoRA (`add_lora`: low-rank adapters on the attention and MLP
projections of every block, the base weights frozen).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from models.synophsis import SiT_models
from utils import extract_model_state_dict

TABLE = {'modality': 0, 'laterality': 1, 'fov': 2, 'location': 3, 'manufacturer': 4, 'device': 5, 'type': 6}


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale


def add_lora(sit, rank, alpha=None):
    """Freeze the model and add LoRA to qkv / proj / fc1 / fc2 of every block. Returns the LoRA parameters."""
    sit.requires_grad_(False)
    alpha = alpha or rank
    for blk in sit.blocks:
        blk.attn.qkv = LoRALinear(blk.attn.qkv, rank, alpha)
        blk.attn.proj = LoRALinear(blk.attn.proj, rank, alpha)
        blk.mlp.fc1 = LoRALinear(blk.mlp.fc1, rank, alpha)
        blk.mlp.fc2 = LoRALinear(blk.mlp.fc2, rank, alpha)
    return [p for n, p in sit.named_parameters() if 'lora_' in n]


def _extend(table, old_n, sources):
    """Embedding with rows [0, old_n) kept, one new row per source row after them, then the old null row (index old_n)."""
    new = nn.Embedding(old_n + len(sources) + 1, table.embedding_dim).to(table.weight.device)
    with torch.no_grad():
        new.weight[:old_n] = table.weight[:old_n]
        for k, s in enumerate(sources):
            new.weight[old_n + k] = table.weight[s]
        new.weight[old_n + len(sources)] = table.weight[old_n]
    return new


def extend_label_tables(sit, new_rows):
    """new_rows: {table name: [source row of each new label]}. Appends the rows (copies of their sources) and moves each
    table's null row to the end. Returns {table: (first new index, number of rows)}, for training only the new rows."""
    added = {}
    for name, sources in new_rows.items():
        if not sources:
            continue
        i = TABLE[name]
        emb = sit.y_embedder.embeddings
        old_n = sit.y_embedder.dims[i]
        emb[i] = _extend(emb[i], old_n, sources)
        dims = list(sit.y_embedder.dims)
        dims[i] = old_n + len(sources)
        sit.y_embedder.dims = dims
        if name == 'modality':                                         # the per-image modality embedding uses the same ids
            pm = sit.paired_2d_modality_embed
            pm.embedding_table = _extend(pm.embedding_table, pm.num_classes, sources)
            pm.num_classes = old_n + len(sources)
        added[name] = (old_n, len(sources))
    return added


class Cross2DSynOphsis(nn.Module):
    def __init__(self, sit):
        super().__init__()
        self.sit = sit
        self.meta_gate = nn.Parameter(torch.zeros(1))

    def null_meta(self, B, device):
        dims = list(self.sit.y_embedder.dims)
        return torch.tensor(dims + [0.0, 0.0, 1.0], device=device, dtype=torch.float32).unsqueeze(0).repeat(B, 1)

    def forward(self, x, t, meta, observed, valid, grad_ckpt=False):
        """x [B, n, 4, 32, 32] (targets noised, conditions clean), t [B], meta [B, n, 10], observed / valid [B, n] bool.
        Returns the velocity [B, n, 4, 32, 32] and the REPA projections [B, n, 256, D]."""
        m = self.sit
        B, n = x.shape[:2]
        tok = m.x_embedder_2d(x.reshape(B * n, x.shape[2], 1, *x.shape[3:]))
        tok = tok.reshape(B * n, -1, tok.shape[-1])
        S = tok.shape[1]
        tok = tok + m.pos_embed_spatial
        tok = tok + m.token_type_embed(torch.ones(B * n, dtype=torch.long, device=x.device)).unsqueeze(1)
        tok = tok + m.paired_2d_modality_embed(meta[..., 0].reshape(-1).long(), False).unsqueeze(1)
        tok = tok + m.observed_type_embed(observed.reshape(-1).long()).unsqueeze(1)
        tok = tok + self.meta_gate * m.y_embedder(meta.reshape(B * n, -1), False).unsqueeze(1)
        h = tok.reshape(B, n * S, -1)
        c = m.t_embedder(t) + m.y_embedder(self.null_meta(B, x.device), False)
        mask = None if bool(valid.all()) else valid.repeat_interleave(S, dim=1).float()
        zs = None
        for i, blk in enumerate(m.blocks):
            if grad_ckpt and self.training:
                h = torch.utils.checkpoint.checkpoint(blk, h, c, mask, None, use_reentrant=False)
            else:
                h = blk(h, c, mask=mask, context=None)
            if (i + 1) == m.encoder_depth:
                zs = m.projectors_2d[0](h)
        out = m.final_layer_2d(h, c).reshape(B * n, S, -1)
        g = int(math.sqrt(S))
        v = m.unpatchify(out, d=1, h=g, w=g, out_channels=m.in_channels_2d, t_patch_size=1).squeeze(2)
        return v.reshape(B, n, *v.shape[1:]), zs.reshape(B, n, S, -1)


def build(model_name, encoder_depth, model_ckpt=None, num_classes=14, cross_attn_dim=1152, teacher_dim=1024, device='cpu'):
    """A SynOphsis model (EMA weights of model_ckpt if given) wrapped for image sets."""
    sit = SiT_models[model_name](input_size=32, num_classes=num_classes, use_cfg=True, z_dims_2d=[teacher_dim], z_dims_3d=[teacher_dim],
                                 encoder_depth=encoder_depth, text_embed_dim=768, cross_attn_dim=cross_attn_dim, fused_attn=True,
                                 qk_norm=False)
    if model_ckpt:
        sd = extract_model_state_dict(torch.load(model_ckpt, map_location='cpu', weights_only=False))
        msg = sit.load_state_dict(sd, strict=False)
        if msg.missing_keys or msg.unexpected_keys:
            raise RuntimeError(f'checkpoint does not match the model: missing {msg.missing_keys[:5]}, unexpected {msg.unexpected_keys[:5]}')
    return Cross2DSynOphsis(sit).to(device)


def setup_model(args, device):
    """Model, labels and the trainable parameters of a 2D-to-2D run, as its args.json describes them."""
    from cross2d.data import Labels
    labels = Labels(args.new_label)
    model = build(args.model, args.encoder_depth, args.model_ckpt, device=device)
    added = extend_label_tables(model.sit, labels.new_rows)
    model = model.to(device)
    if args.lora_rank > 0:
        add_lora(model.sit, args.lora_rank)
    model.meta_gate.requires_grad_(True)
    tables = {'modality': [model.sit.y_embedder.embeddings[0].weight, model.sit.paired_2d_modality_embed.embedding_table.weight],
              'laterality': [model.sit.y_embedder.embeddings[1].weight], 'fov': [model.sit.y_embedder.embeddings[2].weight],
              'location': [model.sit.y_embedder.embeddings[3].weight], 'manufacturer': [model.sit.y_embedder.embeddings[4].weight],
              'device': [model.sit.y_embedder.embeddings[5].weight]}
    for name, (start, k) in added.items():                             # new label rows learn; with LoRA the old rows stay frozen
        for w in tables[name]:
            w.requires_grad_(True)
            if args.lora_rank > 0:
                keep = torch.zeros(w.shape[0], 1, device=w.device)
                keep[start:start + k] = 1
                w.register_hook(lambda g, m=keep: g * m)
    return model.to(device), labels
