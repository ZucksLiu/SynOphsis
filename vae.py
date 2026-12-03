"""The Stable Diffusion VAE (stabilityai/sd-vae-ft-mse), shared by all modalities.

Volumes are encoded slice-wise: every three consecutive B-scans form one RGB image,
so a 60-B-scan thin volume gives 20 latent frames and a 240-B-scan thick volume 80,
each 4 x 32 x 32 at 256 x 256.
"""
import torch
from diffusers.models import AutoencoderKL

VAE_NAME = "stabilityai/sd-vae-ft-mse"
LATENT_SCALE = 0.18215


def load_vae(device, name=VAE_NAME):
    vae = AutoencoderKL.from_pretrained(name).to(device)
    vae.eval()
    vae.requires_grad_(False)
    return vae


@torch.no_grad()
def encode_moments(vae, x, chunk_size=8):
    """x: [N, 3, H, W] with values in [0, 255]. Returns cat(mean, std) of the posterior, [N, 8, H/8, W/8]."""
    x = x.to(torch.float32) / 127.5 - 1
    out = []
    for xb in x.split(int(chunk_size)):
        d = vae.encode(xb)["latent_dist"]
        out.append(torch.cat([d.mean, d.std], dim=1))
    return torch.cat(out)


@torch.no_grad()
def sample_posterior(moments, latents_scale=1., latents_bias=0.):
    """Draw z = mean + std * eps from VAE moments [B, 8, ...] and apply the latent scale and bias."""
    mean, std = torch.chunk(moments, 2, dim=1)
    z = mean + std * torch.randn_like(mean)

    if torch.is_tensor(latents_scale):
        while latents_scale.ndim < z.ndim:
            latents_scale = latents_scale.unsqueeze(-1)
        while latents_scale.ndim > z.ndim:
            latents_scale = latents_scale.squeeze(-1)

    if torch.is_tensor(latents_bias):
        while latents_bias.ndim < z.ndim:
            latents_bias = latents_bias.unsqueeze(-1)
        while latents_bias.ndim > z.ndim:
            latents_bias = latents_bias.squeeze(-1)

    return z * latents_scale + latents_bias


def latent_scale_and_bias(device):
    scale = torch.tensor([LATENT_SCALE] * 4).view(1, 4, 1, 1, 1).to(device)
    bias = torch.tensor([0.0] * 4).view(1, 4, 1, 1, 1).to(device)
    return scale, bias
