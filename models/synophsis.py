# SynOphsis: a joint 2D/3D ophthalmic diffusion transformer.
#
# The backbone follows SiT / REPA (MIT License; see THIRD_PARTY_NOTICES.md). This repository is CC BY-NC-SA 4.0 (LICENSE).
# References:
#   SiT:   https://github.com/willisma/SiT
#   REPA:  https://github.com/sihyun-yu/REPA
#   GLIDE: https://github.com/openai/glide-text2im
#   MAE:   https://github.com/facebookresearch/mae

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import to_2tuple
from timm.models.vision_transformer import Mlp


#################################################################################
#                         Spatio-temporal patch embedding                       #
#################################################################################

# Adapted from MAE-ST (https://github.com/facebookresearch/mae_st).
class PatchEmbed3D(nn.Module):
    """Image to Patch Embedding"""

    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        # temporal related:
        frames=32,
        t_patch_size=4,
        t_dim=0,
    ):
        super().__init__()
        if isinstance(img_size, int):
            img_size = (img_size, img_size)

        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.t_dim = t_dim

        assert img_size[1] % patch_size[1] == 0
        assert img_size[0] % patch_size[0] == 0
        assert frames % t_patch_size == 0
        assert t_dim in [0, 1], "t_dim should be 0 or 1, indicating temporal dimension"
        num_patches = (
            (img_size[1] // patch_size[1])
            * (img_size[0] // patch_size[0])
            * (frames // t_patch_size)
        )
        if t_dim == 0:
            self.input_size = (
                frames // t_patch_size,
                img_size[0] // patch_size[0],
                img_size[1] // patch_size[1],
            )
        else:
            self.input_size = (
                img_size[0] // patch_size[0],
                frames // t_patch_size,
                img_size[1] // patch_size[1],
            )

        self.img_size = img_size
        self.patch_size = patch_size

        self.frames = frames
        self.t_patch_size = t_patch_size

        self.num_patches = num_patches

        self.grid_size = img_size[0] // patch_size[0]
        self.t_grid_size = frames // t_patch_size
        if t_dim == 0:
            kernel_size = [t_patch_size] + list(patch_size)
        else:
            kernel_size = [patch_size[0], t_patch_size, patch_size[1]]
        self.proj = nn.Conv3d(
            in_chans, embed_dim, kernel_size=kernel_size, stride=kernel_size
        )

    def forward(self, x):
        if self.t_dim == 0:
            B, C, T, H, W = x.shape
            assert (
                H == self.img_size[0] and W == self.img_size[1]
            ), f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
            x = self.proj(x).flatten(3)
            x = torch.einsum("ncts->ntsc", x)  # [N, T, H*W, C]

        else:
            B, C, H, T, W = x.shape
            assert (
                H == self.img_size[0] and W == self.img_size[1]
            ), f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
            x = self.proj(x)
            x = torch.einsum("nchtw->nhtwc", x)  # [N, T, H*W, C]
        return x




class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_norm=False, attn_drop=0., proj_drop=0., norm_layer=nn.LayerNorm, context_dim=None, cross_attn_dim=None):
        super().__init__()
        self.context_dim = context_dim
        if self.context_dim is not None and cross_attn_dim is not None:
            self.inner_dim = cross_attn_dim
        else:
            self.inner_dim = dim
        assert self.inner_dim % num_heads == 0, 'inner_dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = self.inner_dim // num_heads
        self.scale = self.head_dim ** -0.5

        if self.context_dim is not None:
            self.q = nn.Linear(dim, self.inner_dim, bias=qkv_bias)
            self.kv = nn.Linear(context_dim, self.inner_dim * 2, bias=qkv_bias)
        else:
            self.qkv = nn.Linear(dim, self.inner_dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()

        self.attn_drop_p = attn_drop

        self.proj = nn.Linear(self.inner_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, context=None,attn_mask=None):
        B, N, C = x.shape
        if self.context_dim is not None and context is not None:
            q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            kv = self.kv(context).reshape(B, context.shape[1], 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            k, v = kv.unbind(0)
        else:
            qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        sdpa_mask = None
        if attn_mask is not None:
            mask_expanded = attn_mask[:, None, None, :].to(dtype=q.dtype, device=q.device)
            min_val = torch.finfo(q.dtype).min
            sdpa_mask = (1.0 - mask_expanded) * min_val

        x = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=sdpa_mask,
            dropout_p=self.attn_drop_p if self.training else 0.0,
            scale=self.scale
        )

        x = x.transpose(1, 2).reshape(B, N, self.inner_dim)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

def build_mlp(hidden_size, projector_dim, z_dim):
    return nn.Sequential(
                nn.Linear(hidden_size, projector_dim),
                nn.LayerNorm(projector_dim),
                nn.SiLU(),
                nn.Linear(projector_dim, projector_dim),
                nn.SiLU(),
                nn.Linear(projector_dim, z_dim),
            )

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################
class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def positional_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        self.timestep_embedding = self.positional_embedding
        t_freq = self.timestep_embedding(t, dim=self.frequency_embedding_size).to(t.dtype)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size, dropout_prob):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + use_cfg_embedding, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        embeddings = self.embedding_table(labels)
        return embeddings


#################################################################################
#                                 Core SiT Model                                #
#################################################################################

class SiTBlock(nn.Module):
    """
    A SiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, context_dim=None, cross_attn_dim=None, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(
            hidden_size, num_heads=num_heads, qkv_bias=True, qk_norm=block_kwargs["qk_norm"]
            )
        if "fused_attn" in block_kwargs.keys():
            self.attn.fused_attn = block_kwargs["fused_attn"]
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(
            in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0
            )

        self.context_dim = context_dim
        if self.context_dim is not None:
            self.norm_cross = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
            self.cross_attn = Attention(
                hidden_size, num_heads=num_heads, qkv_bias=True,
                qk_norm=block_kwargs["qk_norm"], context_dim=context_dim, cross_attn_dim=cross_attn_dim
            )
            mod_out_dim = 9 * hidden_size
        else:
            mod_out_dim = 6 * hidden_size

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, mod_out_dim, bias=True)
        )

    def forward(self, x, c, mask=None, context=None):
        if self.context_dim is not None:
            shift_msa, scale_msa, gate_msa, shift_cross, scale_cross, gate_cross, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(9, dim=-1)
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)

        x = x + gate_msa.unsqueeze(1) * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa),
            attn_mask=mask
        )

        if self.context_dim is not None and context is not None:
            x = x + gate_cross.unsqueeze(1) * self.cross_attn(
                modulate(self.norm_cross(x), shift_cross, scale_cross),
                context=context
            )

        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels, t_patch_size=1):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, (t_patch_size * patch_size ** 2) * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class CompositeLabelEmbedder(nn.Module):
    """
    Embeds composite labels (Modality + Metadata) into vector representations.
    Inputs: [B, 6] -> [Modality, Lat, FOV, Loc, Mfr, Dev]
    """
    def __init__(self, composite_dims, hidden_size, dropout_prob):
        super().__init__()
        self.dropout_prob = dropout_prob
        self.dims = composite_dims

        self.embeddings = nn.ModuleList([
            nn.Embedding(dim + 1, hidden_size) for dim in self.dims
        ])

        self.continuous_proj = nn.Sequential(
            nn.Linear(3, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size)
        )

        self.final_proj = nn.Linear(hidden_size, hidden_size)

    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1

        labels = labels.clone()

        if drop_ids.any():
            for i, dim in enumerate(self.dims):
                labels[drop_ids, i] = dim

        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        discrete_emb = 0
        for i, emb_layer in enumerate(self.embeddings):
            discrete_emb = discrete_emb + emb_layer(labels[:, i].long())
        continuous_data = labels[:, 7:] # [B, 3]
        continuous_emb = self.continuous_proj(continuous_data)
        return self.final_proj(discrete_emb + continuous_emb)

class SiT(nn.Module):
    """
    SynOphsis backbone: one SiT that denoises 2D images, thin OCT volumes and
    thick OCT/OCTA volumes, with the paired 2D view of a volume appended to its
    token sequence (joint tokens).
    """
    def __init__(
        self,
        path_type='edm',
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        decoder_hidden_size=768,
        encoder_depth=8,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        num_classes=1000,
        max_frames=20,
        use_cfg=False,
        z_dims_2d=[768],
        z_dims_3d=[768],
        projector_dim=2048,
        in_channels_3d=4,
        in_channels_2d=4,
        frames_thin=20,
        frames_thick=80,
        t_patch_size_thick=4,
        text_embed_dim=None,
        cross_attn_dim=768,
        **block_kwargs # fused_attn, qk_norm
    ):
        super().__init__()
        self.path_type = path_type
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.use_cfg = use_cfg
        self.num_classes = num_classes
        self.z_dims_2d = z_dims_2d
        self.z_dims_3d = z_dims_3d
        self.encoder_depth = encoder_depth

        self.in_channels_3d = in_channels_3d
        self.in_channels_2d = in_channels_2d
        self.t_patch_size_thick = t_patch_size_thick

        self.text_embed_dim = text_embed_dim

        # patch embedders
        self.x_embedder_2d = PatchEmbed3D(
            img_size=input_size, patch_size=patch_size,
            in_chans=in_channels_2d,
            embed_dim=hidden_size,
            frames=1, t_patch_size=1, t_dim=0
        )

        self.x_embedder_thin = PatchEmbed3D(
            img_size=input_size, patch_size=patch_size,
            in_chans=in_channels_3d,
            embed_dim=hidden_size,
            frames=frames_thin, t_patch_size=1, t_dim=0
        )

        self.x_embedder_thick = PatchEmbed3D(
            img_size=input_size, patch_size=patch_size,
            in_chans=in_channels_3d,
            embed_dim=hidden_size,
            frames=frames_thick, t_patch_size=t_patch_size_thick, t_dim=0
        )

        # positional embeddings
        self.grid_size = input_size // patch_size
        self.num_spatial_patches = self.grid_size ** 2
        self.pos_embed_spatial = nn.Parameter(
            torch.zeros(1, self.num_spatial_patches, hidden_size)
        )

        self.num_temporal_patches = self.x_embedder_thick.num_patches // self.num_spatial_patches
        self.pos_embed_temporal = nn.Parameter(
            torch.zeros(1, self.num_temporal_patches, hidden_size)
        )

        # shared components
        self.t_embedder = TimestepEmbedder(hidden_size)

        # metadata label: [modality, laterality, FOV, location, manufacturer, device, data type]
        # plus 3 continuous values [is_cropped, start, end]
        composite_dims = [num_classes, 3, 5, 4, 4, 5, 3]
        self.y_embedder = CompositeLabelEmbedder(
            composite_dims, hidden_size, class_dropout_prob
        )

        self.blocks = nn.ModuleList([
            SiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, context_dim=text_embed_dim, cross_attn_dim=cross_attn_dim, **block_kwargs) for _ in range(depth)
        ])
        self.projectors_2d = nn.ModuleList([
            build_mlp(hidden_size, projector_dim, z_dim) for z_dim in z_dims_2d
        ])
        self.projectors_3d = nn.ModuleList([
            build_mlp(hidden_size, projector_dim, z_dim) for z_dim in z_dims_3d
        ])

        self.final_layer_2d = FinalLayer(decoder_hidden_size, patch_size, in_channels_2d, t_patch_size=1)
        self.final_layer_thin = FinalLayer(decoder_hidden_size, patch_size, in_channels_3d, t_patch_size=1)
        self.final_layer_thick = FinalLayer(decoder_hidden_size, patch_size, in_channels_3d, t_patch_size=t_patch_size_thick)

        # joint tokens: token type (0 volume, 1 2D), paired-view modality, observed or generated
        self.token_type_embed = nn.Embedding(2, hidden_size)
        self.paired_2d_modality_embed = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)
        self.observed_type_embed = nn.Embedding(2, hidden_size)

        self.gradient_checkpointing = False

        self.initialize_weights()

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Init Patch Embedders
        for embedder in [self.x_embedder_2d, self.x_embedder_thin, self.x_embedder_thick]:
            w = embedder.proj.weight.data
            nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
            nn.init.constant_(embedder.proj.bias, 0)

        # Init Label & Time Embedders
        for emb in self.y_embedder.embeddings:
            nn.init.normal_(emb.weight, std=0.02)
        for layer in self.y_embedder.continuous_proj:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0)
        nn.init.xavier_uniform_(self.y_embedder.final_proj.weight)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        for fl in [self.final_layer_2d, self.final_layer_thin, self.final_layer_thick]:
            nn.init.constant_(fl.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(fl.adaLN_modulation[-1].bias, 0)
            nn.init.constant_(fl.linear.weight, 0)
            nn.init.constant_(fl.linear.bias, 0)

        pos_embed_spatial = get_2d_sincos_pos_embed(
            self.pos_embed_spatial.shape[-1],
            self.grid_size
        )
        self.pos_embed_spatial.data.copy_(torch.from_numpy(pos_embed_spatial).float().unsqueeze(0))

        pos_embed_temporal = get_1d_sincos_pos_embed_from_grid(
            self.pos_embed_temporal.shape[-1],
            np.arange(self.num_temporal_patches)
        )
        self.pos_embed_temporal.data.copy_(torch.from_numpy(pos_embed_temporal).float().unsqueeze(0))

        nn.init.normal_(self.paired_2d_modality_embed.embedding_table.weight, std=0.02)
        nn.init.normal_(self.token_type_embed.weight, std=0.02)
        nn.init.normal_(self.observed_type_embed.weight, std=0.02)

    def unpatchify(self, x, d, h, w, out_channels, t_patch_size):
        c = out_channels
        p = self.patch_size
        p_t = t_patch_size

        x = x.reshape(shape=(x.shape[0], d, h, w, p_t, p, p, c))
        x = x.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()
        imgs = x.reshape(shape=(x.shape[0], c, d * p_t, h * p, w * p))
        return imgs

    def _embed_paired_2d_tokens(self, cond_imgs, cond_mods=None, cond_is_observed=None):
        if cond_imgs is None or len(cond_imgs) == 0 or cond_imgs[0] is None:
            return None

        img = cond_imgs[0]
        if img.ndim == 4:
            img = img.unsqueeze(2)   # [B,4,1,H,W]
        elif img.ndim == 5:
            if img.shape[1] == self.in_channels_2d and img.shape[2] == 1:
                pass
            elif img.shape[1] == 1 and img.shape[2] == self.in_channels_2d:
                img = img.permute(0, 2, 1, 3, 4).contiguous()
            else:
                raise ValueError(f"Unexpected paired 2D latent shape: {img.shape}")
        else:
            raise ValueError(f"Unexpected paired 2D latent ndim: {img.ndim}")

        img = img.to(dtype=self.x_embedder_2d.proj.weight.dtype)
        tok = self.x_embedder_2d(img)   # [B,S,C] or [B,1,S,C]
        if tok.ndim == 3:
            tok = tok.unsqueeze(1)

        B = tok.shape[0]
        tok = tok + self.pos_embed_spatial.unsqueeze(1)
        tok = tok.reshape(B, -1, tok.shape[-1])   # [B,S,C]

        type_ids = torch.ones(B, dtype=torch.long, device=tok.device)
        tok = tok + self.token_type_embed(type_ids).unsqueeze(1)

        if cond_mods is not None and len(cond_mods) > 0 and cond_mods[0] is not None:
            mod_ids = cond_mods[0].to(tok.device).long()
            tok = tok + self.paired_2d_modality_embed(mod_ids, self.training).unsqueeze(1)

        if cond_is_observed is None:
            obs_ids = torch.zeros(B, dtype=torch.long, device=tok.device)
        else:
            obs_ids = cond_is_observed.to(tok.device).long()

        tok = tok + self.observed_type_embed(obs_ids).unsqueeze(1)

        return tok

    def _forward_single_modality(self, x, t, y, modality_type, mask=None, context=None, cond_imgs=None, cond_mods=None, cond_is_observed=None):
        if x is None:
            return None, None, None, None
        input_ndim = x.ndim
        if input_ndim == 4:
            x = x.unsqueeze(2) # [B, C, 1, H, W]

        B, C, T, H, W = x.shape
        grid_h = H // self.patch_size
        grid_w = W // self.patch_size
        S_g = grid_h * grid_w # Spatial tokens per frame

        n_3d_tokens = None
        n_cond_tokens = 0
        T_g = None

        if modality_type == '2d':
            x_embed = self.x_embedder_2d(x)

            if x_embed.ndim == 3:
                x_embed = x_embed.unsqueeze(1)

            x = x_embed + self.pos_embed_spatial.unsqueeze(1)

            B, T_g, S_g, C_emb = x.shape
            x = x.reshape(B, T_g * S_g, C_emb)
            type_ids_2d = torch.ones(B, dtype=torch.long, device=x.device)
            x = x + self.token_type_embed(type_ids_2d).unsqueeze(1)

        elif modality_type in ['thin', 'thick']:
            if modality_type == 'thin':
                x_embed = self.x_embedder_thin(x)
                t_ps = 1
            else:
                x_embed = self.x_embedder_thick(x)
                t_ps = self.t_patch_size_thick

            grid_t = T // t_ps

            if x_embed.ndim == 3:
                x_embed = x_embed.reshape(B, grid_t, grid_h * grid_w, -1)

            B, T_g, S_g, C_emb = x_embed.shape

            pos_spat = self.pos_embed_spatial.unsqueeze(1)
            pos_temp = self.pos_embed_temporal[:, :T_g, :].unsqueeze(2)

            x = x_embed + pos_spat + pos_temp
            x = x.reshape(B, T_g * S_g, C_emb)

            type_ids_3d = torch.zeros(B, dtype=torch.long, device=x.device)
            x = x + self.token_type_embed(type_ids_3d).unsqueeze(1)

            n_3d_tokens = x.shape[1]

            cond_tokens = self._embed_paired_2d_tokens(cond_imgs, cond_mods, cond_is_observed=cond_is_observed)   # [B,Ncond,C] or None
            if cond_tokens is not None:
                n_cond_tokens = cond_tokens.shape[1]
                x = torch.cat([x, cond_tokens], dim=1)   # [B, N3d+Ncond, C]
        else:
            raise ValueError(f"Unknown modality type: {modality_type}")

        token_mask = None
        if mask is not None:
            mask = mask.to(x.device)

            if modality_type in ['thin', 'thick']:
                if mask.shape[1] == T_g:
                    token_mask = mask.repeat_interleave(S_g, dim=1)   # [B,N3d]
                else:
                    mask_reshaped = F.interpolate(
                        mask.unsqueeze(1).float(),
                        size=T_g,
                        mode='nearest'
                    ).squeeze(1).bool()
                    token_mask = mask_reshaped.repeat_interleave(S_g, dim=1)

                if n_cond_tokens > 0:
                    cond_mask = torch.ones(
                        (B, n_cond_tokens),
                        dtype=token_mask.dtype,
                        device=token_mask.device
                    )
                    token_mask = torch.cat([token_mask, cond_mask], dim=1)

        t_embed = self.t_embedder(t)
        y_embed = self.y_embedder(y, self.training)
        c = t_embed + y_embed

        zs_student = None
        zs_student_paired_2d = None
        for i, block in enumerate(self.blocks):
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    block,
                    x, c, token_mask, context,
                    use_reentrant=False
                )
            else:
                x = block(x, c, mask=token_mask, context=context)
            if (i + 1) == self.encoder_depth:
                if modality_type in ['thin', 'thick'] and n_3d_tokens is not None:
                    zs_student = x[:, :n_3d_tokens, :]
                    zs_student_paired_2d = x[:, n_3d_tokens:, :] if n_cond_tokens > 0 else None
                else:
                    zs_student = x
                    zs_student_paired_2d = None

        if modality_type == '2d':
            x_2d = self.final_layer_2d(x, c)
            x_2d = self.unpatchify(
                x_2d,
                d=1,
                h=grid_h,
                w=grid_w,
                out_channels=self.in_channels_2d,
                t_patch_size=1
            )
            if input_ndim == 4:
                x_2d = x_2d.squeeze(2)
            return x_2d, None, zs_student, None

        elif modality_type == 'thin':
            x_3d_tokens = x[:, :n_3d_tokens, :]
            x_2d_tokens = x[:, n_3d_tokens:, :] if n_cond_tokens > 0 else None

            x_3d = self.final_layer_thin(x_3d_tokens, c)
            x_3d = self.unpatchify(
                x_3d,
                d=T_g,
                h=grid_h,
                w=grid_w,
                out_channels=self.in_channels_3d,
                t_patch_size=1
            )

            x_paired_2d = None
            if x_2d_tokens is not None:
                x_paired_2d = self.final_layer_2d(x_2d_tokens, c)
                x_paired_2d = self.unpatchify(
                    x_paired_2d,
                    d=1,
                    h=grid_h,
                    w=grid_w,
                    out_channels=self.in_channels_2d,
                    t_patch_size=1
                ).squeeze(2)

            return x_3d, x_paired_2d, zs_student, zs_student_paired_2d

        elif modality_type == 'thick':
            x_3d_tokens = x[:, :n_3d_tokens, :]
            x_2d_tokens = x[:, n_3d_tokens:, :] if n_cond_tokens > 0 else None

            x_3d = self.final_layer_thick(x_3d_tokens, c)
            x_3d = self.unpatchify(
                x_3d,
                d=T_g,
                h=grid_h,
                w=grid_w,
                out_channels=self.in_channels_3d,
                t_patch_size=self.t_patch_size_thick
            )

            x_paired_2d = None
            if x_2d_tokens is not None:
                x_paired_2d = self.final_layer_2d(x_2d_tokens, c)
                x_paired_2d = self.unpatchify(
                    x_paired_2d,
                    d=1,
                    h=grid_h,
                    w=grid_w,
                    out_channels=self.in_channels_2d,
                    t_patch_size=1
                ).squeeze(2)

            return x_3d, x_paired_2d, zs_student, zs_student_paired_2d

        else:
            raise ValueError(f"Unknown modality type: {modality_type}")

    def forward(self, data_dict, **kwargs):
        """
        data_dict holds, per modality m in {thick, thin, 2d}: x_m (noisy latent), t_m, y_m
        (metadata label), and optionally mask_m, context_m (text tokens), and for volumes
        cond_imgs_m / cond_mods_m / paired_2d_inpaint_mask_m (the paired 2D view).

        Returns (out_thick, out_thin, out_2d, out_2d_from_thick, out_2d_from_thin, projections),
        where projections holds the REPA projections of the encoder_depth-th layer.
        """
        projections_dict = {}

        output_3d_thick = None
        output_3d_thin = None
        output_2d = None

        output_2d_from_thick = None
        output_2d_from_thin = None

        if 'x_thick' in data_dict and data_dict['x_thick'] is not None:
            out_3d, out_paired_2d, latent, latent_paired_2d = self._forward_single_modality(
                data_dict['x_thick'],
                data_dict['t_thick'],
                data_dict['y_thick'],
                modality_type='thick',
                mask=data_dict.get('mask_thick'),
                context=data_dict.get('context_thick'),
                cond_imgs=data_dict.get('cond_imgs_thick'),
                cond_mods=data_dict.get('cond_mods_thick'),
                cond_is_observed=data_dict.get('paired_2d_inpaint_mask_thick'),
            )
            output_3d_thick = out_3d
            output_2d_from_thick = out_paired_2d
            if latent is not None:
                projections_dict['thick'] = self.projectors_3d[0](latent)
            if latent_paired_2d is not None:
                projections_dict['thick_paired_2d'] = self.projectors_2d[0](latent_paired_2d)

        if 'x_thin' in data_dict and data_dict['x_thin'] is not None:
            out_3d, out_paired_2d, latent, latent_paired_2d = self._forward_single_modality(
                data_dict['x_thin'],
                data_dict['t_thin'],
                data_dict['y_thin'],
                modality_type='thin',
                mask=data_dict.get('mask_thin'),
                context=data_dict.get('context_thin'),
                cond_imgs=data_dict.get('cond_imgs_thin'),
                cond_mods=data_dict.get('cond_mods_thin'),
                cond_is_observed=data_dict.get('paired_2d_inpaint_mask_thin'),
            )
            output_3d_thin = out_3d
            output_2d_from_thin = out_paired_2d
            if latent is not None:
                projections_dict['thin'] = self.projectors_3d[0](latent)
            if latent_paired_2d is not None:
                projections_dict['thin_paired_2d'] = self.projectors_2d[0](latent_paired_2d)

        if 'x_2d' in data_dict and data_dict['x_2d'] is not None:
            out_2d, _, latent, _ = self._forward_single_modality(
                data_dict['x_2d'],
                data_dict['t_2d'],
                data_dict['y_2d'],
                modality_type='2d',
                context=data_dict.get('context_2d'),
            )
            output_2d = out_2d
            if latent is not None:
                projections_dict['2d'] = self.projectors_2d[0](latent)

        return (
            output_3d_thick,
            output_3d_thin,
            output_2d,
            output_2d_from_thick,
            output_2d_from_thin,
            projections_dict
        )

#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb

#################################################################################
#                                   SiT Configs                                  #
#################################################################################

def SiT_XL_2(**kwargs):
    return SiT(depth=28, hidden_size=1152, decoder_hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

def SiT_L_2(**kwargs):
    return SiT(depth=24, hidden_size=1024, decoder_hidden_size=1024, patch_size=2, num_heads=16, **kwargs)

def SiT_B_2(**kwargs):
    return SiT(depth=12, hidden_size=768, decoder_hidden_size=768, patch_size=2, num_heads=12, **kwargs)


SiT_models = {
    'SiT-XL/2': SiT_XL_2,
    'SiT-L/2':  SiT_L_2,
    'SiT-B/2':  SiT_B_2,
}
