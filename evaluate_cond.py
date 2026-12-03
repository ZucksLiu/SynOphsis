"""Conditional generation: complete a volume, and its paired 2D view, from a partial observation.

A volume of D latent slices (each slice holds three consecutive B-scans) is generated given:
  Mid      the middle slice, D // 2
  Span     the first, middle and last slices
  First    the first slice
  Last     the last slice
  2D       the paired 2D view and no slice
  2D+Mid   the paired 2D view and the middle slice
  2D+Sparse the paired 2D view and every third slice from the first (7 of 20 thin, 27 of 80 thick)

Per case:
  PSNR, SSIM   per B-scan in [0, 1], averaged over the B-scans that were not given
  D-LPIPS      1000 x the mean squared difference between the mean-pooled DINOv3 3D features of the
               whole generated and the whole real volume, given slices included
Under Mid, Span, First and Last the paired 2D view is generated with the volume and scored the same way
(PSNR_2d, SSIM_2d, D-LPIPS_2d with the 2D DINOv3). Reported numbers are means over cases.

The noise comes from one CUDA generator seeded once per process and is drawn case by case, in dataset order
(thick OCT, thick OCTA, thin), and condition by condition in the order above, so a case's result depends on
everything run before it. The paper's tables are one process over all three buckets and seven conditions,
100 cases per bucket, SDE with 100 steps, cfg 1.0, seed 0. Under torchrun, cases are split over ranks and
rank r uses seed + r.
"""
import argparse
import csv
import json
import os
import statistics
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from data.thick_aireadi import NUM_BSCANS as THICK_BSCANS
from data.thin_oct import NUM_BSCANS as THIN_BSCANS
from dataset import OphthalmicUnifiedDataset, unified_collate_fn
from generation import (VolumeWrapper, build_context, decode_2d_latents, decode_3d_latents,
                        encode_2d_to_latent, encode_volume_to_latents, load_synophsis)
from models.synophsis import SiT_models
from models.text_encoder import MedicalTextEncoder
from samplers import inpainting_euler_maruyama_sampler, inpainting_euler_sampler
from utils import load_encoders, preprocess_raw_image
from vae import latent_scale_and_bias, load_vae

BUCKETS = ("thin", "thick_oct", "thick_octa")
CONDITIONS = ("Mid", "Span", "First", "Last", "2D", "2D+Mid", "2D+Sparse")
GIVES_2D = {"2D", "2D+Mid", "2D+Sparse"}
METRICS = (("PSNR", "%.2f"), ("SSIM", "%.3f"), ("D-LPIPS", "%.2f"),
           ("PSNR_2d", "%.2f"), ("SSIM_2d", "%.3f"), ("D-LPIPS_2d", "%.2f"))
LATENT_SLICES = {"thin": THIN_BSCANS // 3, "thick_oct": THICK_BSCANS // 3, "thick_octa": THICK_BSCANS // 3}
VAE_DECODE_BATCH = 4


def observed_slices(condition, d):
    """Latent slices given to the sampler under a condition, for a volume of d latent slices."""
    return {
        "Mid": [d // 2],
        "Span": sorted({0, d // 2, d - 1}),
        "First": [0],
        "Last": [d - 1],
        "2D": [],
        "2D+Mid": [d // 2],
        "2D+Sparse": list(range(0, d, 3)),
    }[condition]


def psnr(gen, gt):
    """Per-image PSNR of [N, C, H, W] images in [0, 1]."""
    mse = (gen - gt).float().pow(2).mean(dim=(1, 2, 3)).clamp(min=1e-12)
    return 10.0 * torch.log10(1.0 / mse)


def ssim(gen, gt, data_range=1.0):
    """Per-image SSIM (11 x 11 Gaussian window, sigma 1.5) of [N, C, H, W] images; RGB is averaged to gray."""
    if gen.shape[1] == 3:
        gen, gt = gen.mean(dim=1, keepdim=True), gt.mean(dim=1, keepdim=True)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    coords = torch.arange(11, device=gen.device, dtype=gen.dtype) - 5.0
    g1d = torch.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
    g1d = g1d / g1d.sum()
    win = (g1d[:, None] @ g1d[None, :])[None, None]

    def conv(x):
        return F.conv2d(x, win, padding=5)

    mu1, mu2 = conv(gen), conv(gt)
    mu11, mu22, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma11 = conv(gen * gen) - mu11
    sigma22 = conv(gt * gt) - mu22
    sigma12 = conv(gen * gt) - mu12
    ssim_map = ((2 * mu12 + c1) * (2 * sigma12 + c2)) / ((mu11 + mu22 + c1) * (sigma11 + sigma22 + c2))
    return ssim_map.mean(dim=(1, 2, 3))


def dino_feature(encoder, x):
    """Mean-pooled patch tokens."""
    feat = encoder.forward_features(x)
    if isinstance(feat, dict):
        feat = feat["x_norm_patchtokens"]
    return feat.mean(dim=1).float()


def d_lpips(f_gen, f_real):
    return 1000.0 * (f_gen.float() - f_real.float()).pow(2).mean(dim=1)


@torch.no_grad()
def evaluate_case(args, b, modality, conditions, model, vae, text_encoder, encoder_2d, encoder_3d, sampler,
                  latents_scale, latents_bias, device):
    """Run every condition on one case (a batch of one); returns {condition: {metric: value}}."""
    volume = b["raw"].to(device).squeeze(1).float()   # [1, D, H, W] in [0, 1]
    _, d_raw, h, w = volume.shape
    d_lat = d_raw // 3
    latent_hw = args.resolution // 8
    y = b["meta_label"].to(device)
    mask = b["mask"].to(device) if b["mask"] is not None else torch.ones(1, d_lat, device=device)
    context, context_null = build_context(text_encoder, b["text"] or [""], device)

    paired_img = paired_mod = paired_missing = None
    if b["cond_2d_img"] is not None and b["cond_2d_img"][0] is not None:
        paired_img = b["cond_2d_img"][0].to(device)
        paired_mod = b["cond_2d_img_mod"][0].to(device)
        paired_missing = b["cond_missing_mask"][0].to(device)
    has_2d = paired_img is not None and not bool(paired_missing.all())

    z = encode_volume_to_latents(vae, volume, latents_scale, latents_bias, chunk_size=1)
    real_3d = dino_feature(encoder_3d, volume.unsqueeze(1))
    z_2d = real_2d = real_2d_feat = None
    if paired_img is not None:
        z_2d = encode_2d_to_latent(vae, paired_img, latents_scale, latents_bias, chunk_size=1)
        real_2d = paired_img.float()
        real_2d = real_2d / 255.0 if real_2d.max() > 1.1 else real_2d
        real_2d_feat = dino_feature(encoder_2d, preprocess_raw_image(real_2d * 255.0))

    results = {}
    for condition in conditions:
        gives_2d = condition in GIVES_2D
        if gives_2d and not has_2d:
            continue
        clean_idx = observed_slices(condition, d_lat)

        x_T = torch.randn(1, 4, d_lat, latent_hw, latent_hw, device=device)
        paired_init = torch.randn(1, 4, latent_hw, latent_hw, device=device)
        keep_2d = torch.full((1, 1, 1, 1), 1.0 if gives_2d else 0.0, device=device)
        if gives_2d:
            paired_init = z_2d.clone()
        cond_imgs = cond_mods = cond_missing = None
        if z_2d is not None:
            cond_imgs, cond_mods, cond_missing = [z_2d if gives_2d else paired_init], [paired_mod], [paired_missing]
        wrapper = VolumeWrapper(model, modality, cond_imgs, cond_mods, cond_missing, keep_2d.view(1))

        vol_lat, pair_lat = sampler(
            args, wrapper, x_T, y, masks=mask, context=context, context_null=context_null,
            num_steps=args.num_steps, cfg_scale=args.cfg_scale, guidance_low=args.guidance_low,
            guidance_high=args.guidance_high, path_type="linear", z_true=z, clean_idx=clean_idx,
            paired_2d_init=paired_init, paired_2d_mods=paired_mod, paired_2d_missing_mask=paired_missing,
            z_true_paired_2d=z_2d if gives_2d else None, paired_2d_keep_mask=keep_2d if gives_2d else None,
        )

        gen = decode_3d_latents(vae, vol_lat.float(), latents_scale, latents_bias, mini_bs=VAE_DECODE_BATCH)
        gen = ((gen.reshape(1, d_raw, h, w) + 1.0) / 2.0).clamp(0, 1)
        given = {3 * i + k for i in clean_idx for k in range(3)}
        scored = [i for i in range(d_raw) if i not in given] or list(range(d_raw))
        gen_frames = gen[:, scored].reshape(-1, 1, h, w)
        real_frames = volume[:, scored].reshape(-1, 1, h, w)
        row = {
            "PSNR": psnr(gen_frames, real_frames).mean().item(),
            "SSIM": ssim(gen_frames, real_frames).mean().item(),
            "D-LPIPS": d_lpips(dino_feature(encoder_3d, gen.unsqueeze(1)), real_3d).item(),
        }

        if not gives_2d and pair_lat is not None and real_2d is not None:
            gen_2d = decode_2d_latents(vae, pair_lat.float(), latents_scale, latents_bias, mini_bs=VAE_DECODE_BATCH)
            gen_2d = ((gen_2d + 1.0) / 2.0).clamp(0, 1)
            row["PSNR_2d"] = psnr(gen_2d, real_2d).item()
            row["SSIM_2d"] = ssim(gen_2d, real_2d).item()
            row["D-LPIPS_2d"] = d_lpips(dino_feature(encoder_2d, preprocess_raw_image(gen_2d * 255.0)), real_2d_feat).item()
        results[condition] = row
    return results


def select_cases(dataset, buckets, max_cases):
    """(global index, local index) of the cases to run, in dataset order: thick OCT, thick OCTA, thin."""
    cases, offset = [], 0
    for ds, ds_type, n in zip(dataset.datasets, dataset.dataset_types, dataset.lens):
        if ds_type == "thick":
            groups = [("thick_oct", [i for i in range(n) if ds.samples[i][1] == "OCT"]),
                      ("thick_octa", [i for i in range(n) if ds.samples[i][1] == "OCTA"])]
        else:
            groups = [("thin", list(range(n)))]
        for bucket, local in groups:
            if bucket in buckets:
                cases += [(offset + i, i) for i in (local[:max_cases] if max_cases > 0 else local)]
        offset += n
    return cases


def summarize(rows, buckets, conditions):
    mean, std, count = {}, {}, {}
    for bucket in buckets:
        for condition in conditions:
            sel = [r for r in rows if r["bucket"] == bucket and r["condition"] == condition]
            if not sel:
                continue
            count.setdefault(bucket, {})[condition] = len(sel)
            for metric, _ in METRICS:
                vals = [r[metric] for r in sel if r.get(metric) is not None]
                if vals:
                    mean.setdefault(bucket, {}).setdefault(condition, {})[metric] = statistics.fmean(vals)
                    std.setdefault(bucket, {}).setdefault(condition, {})[metric] = (
                        statistics.stdev(vals) if len(vals) > 1 else float("nan"))
    return mean, std, count


def write_outputs(output_dir, args, rows, buckets, conditions):
    bucket_rank = {b: i for i, b in enumerate(BUCKETS)}
    cond_rank = {c: i for i, c in enumerate(CONDITIONS)}
    rows = sorted(rows, key=lambda r: (bucket_rank[r["bucket"]], r["case"], cond_rank[r["condition"]]))

    with open(os.path.join(output_dir, "metrics_per_case.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["bucket", "case", "condition"] + [m for m, _ in METRICS])
        writer.writeheader()
        writer.writerows(rows)

    mean, std, count = summarize(rows, buckets, conditions)
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump({
            "settings": vars(args),
            "observed_slices": {b: {c: observed_slices(c, LATENT_SLICES[b]) for c in conditions} for b in buckets},
            "mean": mean, "std": std, "n": count,
        }, f, indent=2)

    lines = ["Means over cases; std across cases is in metrics.json. D-LPIPS is 1000 x DINOv3 feature distance; "
             "_2d rows score the paired 2D view generated with the volume.", ""]
    for bucket in buckets:
        if bucket not in mean:
            continue
        conds = [c for c in conditions if c in mean[bucket]]
        lines += [f"### {bucket}", "", "| | " + " | ".join(conds) + " |", "|---" * (len(conds) + 1) + "|",
                  "| n | " + " | ".join(str(count[bucket][c]) for c in conds) + " |"]
        for metric, fmt in METRICS:
            cells = [fmt % mean[bucket][c][metric] if metric in mean[bucket][c] else "/" for c in conds]
            if any(cell != "/" for cell in cells):
                lines.append(f"| {metric} | " + " | ".join(cells) + " |")
        lines.append("")
    with open(os.path.join(output_dir, "metrics.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


def main(args):
    buckets = [b for b in BUCKETS if b in args.buckets.split(",")]
    conditions = [c for c in CONDITIONS if c in args.conditions.split(",")]
    unknown = (set(args.buckets.split(",")) - set(BUCKETS)) | (set(args.conditions.split(",")) - set(CONDITIONS))
    if unknown:
        raise ValueError(f"Unknown buckets/conditions {sorted(unknown)}; choose from {BUCKETS} and {CONDITIONS}")

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("gloo", timeout=timedelta(hours=48))
    device = torch.device("cuda", local_rank)
    torch.manual_seed(args.seed + rank)
    os.makedirs(args.output_dir, exist_ok=True)

    dataset = OphthalmicUnifiedDataset(
        csv_path_thick_aireadi=args.csv_path_thick_aireadi, base_path_thick_aireadi=args.base_path_thick_aireadi,
        csv_path_3d=args.csv_path_3d, base_path=args.base_path,
        resolution=args.resolution, seed=args.seed, use_text=args.use_text, is_test=True,
    )
    cases = select_cases(dataset, buckets, args.max_cases)[rank::world_size]
    loader = DataLoader(Subset(dataset, [g for g, _ in cases]), batch_size=1, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True, collate_fn=unified_collate_fn)

    encoder_2d, encoder_3d = load_encoders(args.ckpt_path_2d, args.ckpt_path_3d, device, args.resolution)
    model = load_synophsis(args, device, teacher_dim=encoder_2d.embed_dim)
    vae = load_vae(device)
    latents_scale, latents_bias = latent_scale_and_bias(device)
    text_encoder = MedicalTextEncoder(device=device) if args.use_text else None
    sampler = inpainting_euler_maruyama_sampler if args.mode == "sde" else inpainting_euler_sampler

    rows = []
    for (_, case), batch in tqdm(zip(cases, loader), total=len(cases), disable=rank != 0):
        for key, modality in (("3d_thin", "thin"), ("3d_thick", "thick")):
            b = batch[key]
            if b["raw"] is None:
                continue
            bucket = "thin" if modality == "thin" else ("thick_octa" if int(b["label"][0]) == 1 else "thick_oct")
            if bucket not in buckets:
                continue
            results = evaluate_case(args, b, modality, conditions, model, vae, text_encoder, encoder_2d, encoder_3d,
                                    sampler, latents_scale, latents_bias, device)
            rows += [{"bucket": bucket, "case": case, "condition": c, **m} for c, m in results.items()]

    if world_size > 1:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, rows)
        rows = [r for part in gathered for r in part]
    if rank == 0:
        write_outputs(args.output_dir, args, rows, buckets, conditions)
    if world_size > 1:
        dist.destroy_process_group()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # data
    parser.add_argument("--csv-path-3d", type=str, default=None, help="Thin OCT test table (see data/thin_oct.py).")
    parser.add_argument("--base-path", type=str, default=None, help="Root of the thin OCT DICOMs.")
    parser.add_argument("--csv-path-thick-aireadi", type=str, default=None, help="AI-READI retinal_octa test manifest (TSV).")
    parser.add_argument("--base-path-thick-aireadi", type=str, default=None, help="AI-READI dataset/ directory.")
    parser.add_argument("--buckets", type=str, default=",".join(BUCKETS), help=f"Comma-separated subset of {BUCKETS}.")
    parser.add_argument("--conditions", type=str, default=",".join(CONDITIONS),
                        help=f"Comma-separated subset of {CONDITIONS}; always run in this order.")
    parser.add_argument("--max-cases", type=int, default=0, help="First N cases of each bucket (0: all).")
    parser.add_argument("--resolution", type=int, choices=[256], default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    # model
    parser.add_argument("--model-ckpt", type=str, required=True, help="SynOphsis checkpoint (EMA weights are used).")
    parser.add_argument("--model", type=str, default="SiT-B/2", choices=list(SiT_models.keys()))
    parser.add_argument("--num-classes", type=int, default=14)
    parser.add_argument("--encoder-depth", type=int, default=8)
    parser.add_argument("--use-text", action="store_true", help="The checkpoint has text cross-attention (PubMedBERT).")
    parser.add_argument("--cross-attn-dim", type=int, default=1152)
    parser.add_argument("--fused-attn", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--qk-norm", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--ckpt-path-2d", type=str, required=True, help="DINOv3 ViT-L/16 checkpoint scoring the paired 2D view.")
    parser.add_argument("--ckpt-path-3d", type=str, required=True, help="DINOv3 ViT-L/16 checkpoint scoring the volume.")
    # sampler
    parser.add_argument("--mode", type=str, default="sde", choices=["sde", "ode"])
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--guidance-low", type=float, default=0.0)
    parser.add_argument("--guidance-high", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    # output
    parser.add_argument("--output-dir", type=str, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
