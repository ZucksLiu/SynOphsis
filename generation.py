"""Model loading, sampler-facing wrappers and VAE encode/decode shared by the evaluation scripts."""
import torch

from models.synophsis import SiT_models
from utils import extract_model_state_dict
from vae import encode_moments


def load_synophsis(args, device, teacher_dim=1024):
    """
    Build SynOphsis from args (model, num_classes, encoder_depth, use_text, cross_attn_dim, fused_attn, qk_norm)
    and load the EMA weights of args.model_ckpt. teacher_dim is the REPA projector output width (DINOv3 ViT-L: 1024).
    """
    model = SiT_models[args.model](
        input_size=args.resolution // 8,
        num_classes=args.num_classes,
        use_cfg=True,
        z_dims_2d=[teacher_dim],
        z_dims_3d=[teacher_dim],
        encoder_depth=args.encoder_depth,
        text_embed_dim=768 if args.use_text else None,
        cross_attn_dim=args.cross_attn_dim if args.use_text else None,
        fused_attn=args.fused_attn,
        qk_norm=args.qk_norm,
    )
    ckpt = torch.load(args.model_ckpt, map_location="cpu", weights_only=False)
    state_dict = extract_model_state_dict(ckpt)
    del ckpt
    msg = model.load_state_dict(state_dict, strict=False)
    if msg.missing_keys or msg.unexpected_keys:
        raise RuntimeError(f"Checkpoint does not match the model: missing {msg.missing_keys}, unexpected {msg.unexpected_keys}")
    return model.to(device).eval()


def _prepare_cond_payload(x, cond_imgs, cond_mods, cond_missing_mask):
    """Repeat the paired-view inputs when the sampler doubles the batch for classifier-free guidance."""
    if cond_imgs is None:
        return None, None, None
    valid_img = next((img for img in cond_imgs if img is not None), None)
    if valid_img is None:
        return cond_imgs, cond_mods, cond_missing_mask

    target_bs, cond_bs = x.shape[0], valid_img.shape[0]
    if cond_bs == target_bs or target_bs % cond_bs != 0:
        return cond_imgs, cond_mods, cond_missing_mask

    repeat_factor = target_bs // cond_bs

    def _repeat_items(items):
        if items is None:
            return None
        return [None if item is None else torch.cat([item] * repeat_factor, dim=0) for item in items]

    return _repeat_items(cond_imgs), _repeat_items(cond_mods), _repeat_items(cond_missing_mask)


class VolumeWrapper(torch.nn.Module):
    """Adapts SynOphsis to the samplers' model(x, t, y=, masks=, context=, cond_imgs=, ...) call for one volume modality."""

    OUTPUT_INDEX = {"thick": (0, 3), "thin": (1, 4)}   # (volume, paired 2D) positions in the model's outputs

    def __init__(self, model, modality, cond_imgs=None, cond_mods=None, cond_missing_mask=None, cond_is_observed=None):
        super().__init__()
        assert modality in self.OUTPUT_INDEX
        self.model = model
        self.modality = modality
        self.cond_imgs = cond_imgs
        self.cond_mods = cond_mods
        self.cond_missing_mask = cond_missing_mask
        self.cond_is_observed = cond_is_observed

    def forward(self, x, t, **kwargs):
        m = self.modality
        data = {f"x_{m}": x, f"t_{m}": t, f"y_{m}": kwargs.get("y"), f"mask_{m}": kwargs.get("masks")}
        if "context" in kwargs:
            data[f"context_{m}"] = kwargs["context"]

        cond_imgs = kwargs.get("cond_imgs") if kwargs.get("cond_imgs") is not None else self.cond_imgs
        cond_mods = kwargs.get("cond_mods") if kwargs.get("cond_mods") is not None else self.cond_mods
        cond_missing_mask = kwargs.get("cond_missing_mask") if kwargs.get("cond_missing_mask") is not None else self.cond_missing_mask
        cond_is_observed = kwargs.get("cond_is_observed") if kwargs.get("cond_is_observed") is not None else self.cond_is_observed

        cond_imgs, cond_mods, cond_missing_mask = _prepare_cond_payload(x, cond_imgs, cond_mods, cond_missing_mask)
        if cond_is_observed is not None and cond_imgs is not None and cond_imgs[0] is not None:
            if cond_imgs[0].shape[0] == 2 * cond_is_observed.shape[0]:
                cond_is_observed = torch.cat([cond_is_observed, cond_is_observed], dim=0)

        data[f"cond_imgs_{m}"] = cond_imgs
        data[f"cond_mods_{m}"] = cond_mods
        data[f"cond_missing_mask_{m}"] = cond_missing_mask
        data[f"paired_2d_inpaint_mask_{m}"] = cond_is_observed

        out = self.model(data)
        i_vol, i_2d = self.OUTPUT_INDEX[m]
        return out[i_vol], out[i_2d]


class TwoDWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, t, **kwargs):
        out = self.model({"x_2d": x, "t_2d": t, "y_2d": kwargs.get("y"), "context_2d": kwargs.get("context")})
        return out[2], None


def build_context(text_encoder, texts, device):
    """Text tokens for the prompts and for the empty prompt (the null text of classifier-free guidance)."""
    if text_encoder is None:
        return None, None
    texts = [t if isinstance(t, str) else "" for t in texts]
    return text_encoder(texts).to(device), text_encoder([""] * len(texts)).to(device)


def _apply_scale(z, latents_scale, latents_bias):
    for _ in range(4):
        if latents_scale.ndim > z.ndim:
            latents_scale, latents_bias = latents_scale.squeeze(-1), latents_bias.squeeze(-1)
    return z * latents_scale + latents_bias


@torch.no_grad()
def encode_volume_to_latents(vae, raw_3d, latents_scale, latents_bias, chunk_size=8):
    """raw_3d [B, D, H, W] in [0, 1] or [0, 255] -> latents [B, 4, D/3, h, w] (posterior mean)."""
    b, d_raw, h, w = raw_3d.shape
    if d_raw % 3 != 0:
        raise ValueError(f"volume depth {d_raw} is not divisible by 3")
    depth = d_raw // 3
    raw_input = raw_3d.reshape(b, depth, 3, h, w).reshape(b * depth, 3, h, w)
    if raw_input.max() <= 1.1:
        raw_input = raw_input * 255.0
    mean, _ = torch.chunk(encode_moments(vae, raw_input.float(), chunk_size), 2, dim=1)
    lat = _apply_scale(mean, latents_scale.view(1, 4, 1, 1), latents_bias.view(1, 4, 1, 1))
    return lat.reshape(b, depth, 4, lat.shape[-2], lat.shape[-1]).transpose(1, 2).contiguous()


@torch.no_grad()
def encode_2d_to_latent(vae, img_2d, latents_scale, latents_bias, chunk_size=8):
    """img_2d [B, 3, H, W] in [0, 1] or [0, 255] -> latent [B, 4, h, w] (posterior mean)."""
    x = img_2d.to(dtype=torch.float32)
    if x.max() <= 1.1:
        x = x * 255.0
    mean, _ = torch.chunk(encode_moments(vae, x, chunk_size), 2, dim=1)
    return _apply_scale(mean, latents_scale.view(1, 4, 1, 1), latents_bias.view(1, 4, 1, 1))


@torch.no_grad()
def decode_2d_latents(vae, x, latents_scale, latents_bias, mini_bs=16):
    """[B, 4, h, w] -> images [B, 3, H, W] in [-1, 1]."""
    vae_dtype = next(vae.parameters()).dtype
    x = x.to(device=latents_scale.device, dtype=vae_dtype)
    x = (x - latents_bias.view(1, 4, 1, 1).to(vae_dtype)) / latents_scale.view(1, 4, 1, 1).to(vae_dtype)
    return torch.cat([vae.decode(x[i:i + mini_bs]).sample for i in range(0, x.shape[0], mini_bs)], dim=0)


@torch.no_grad()
def decode_3d_latents(vae, x, latents_scale, latents_bias, mini_bs=16):
    """[B, 4, D, h, w] -> [B, D, 3, H, W] in [-1, 1]; each RGB image holds three consecutive B-scans."""
    vae_dtype = next(vae.parameters()).dtype
    b, c, d, h, w = x.shape
    x = x.to(device=latents_scale.device, dtype=vae_dtype)
    x = (x - latents_bias.to(vae_dtype)) / latents_scale.to(vae_dtype)
    x = x.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
    out = torch.cat([vae.decode(x[i:i + mini_bs]).sample for i in range(0, x.shape[0], mini_bs)], dim=0)
    return out.reshape(b, d, 3, out.shape[-2], out.shape[-1])
