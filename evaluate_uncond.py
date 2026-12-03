"""Unconditional-generation metrics: FID on 2D images and FVD on thin and thick volumes, in two feature spaces.

Standard: InceptionV3 (ImageNet) pool features for 2D images and R3D-18 (Kinetics-400) features for volumes;
torchvision loads their weights from $TORCH_HOME/hub/checkpoints (downloading them on first use).
DINO: the mean patch token of the ophthalmic DINOv3 ViT-L teachers (--ckpt-path-2d, --ckpt-path-3d).

Every test item is generated once, with its own metadata label and text prompt, and the generated set of each
group is compared with the real set of that group. Groups are the 2D modalities and the volume buckets 'thin'
(thin OCT), 'thick_oct' and 'thick_octa' (AI-READI). The noise comes from the global RNG seeded with --seed + rank
and is drawn in data order, so a result is fixed by the tables, the batch sizes and the number of processes.
The defaults are the paper's settings: SDE sampler, 100 steps, no guidance, seed 0, batches of one volume or 16 images.

    python evaluate_uncond.py --model-ckpt ... --ckpt-path-2d ... --ckpt-path-3d ... --output-dir ... [tables]
    torchrun --nproc_per_node=N evaluate_uncond.py ...      # test items are sharded over the ranks
"""
import argparse
import json
import os
from collections import defaultdict
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from data.common import MODALITY_TO_INT
from dataset import OphthalmicUnifiedDataset, unified_collate_fn
from generation import TwoDWrapper, VolumeWrapper, build_context, decode_2d_latents, decode_3d_latents, load_synophsis
from models.synophsis import SiT_models
from models.text_encoder import MedicalTextEncoder
from samplers import euler_maruyama_sampler, euler_sampler
from utils import load_encoders, preprocess_raw_image
from vae import latent_scale_and_bias, load_vae

INT_TO_MODALITY = {v: k for k, v in MODALITY_TO_INT.items()}
VOLUME_BUCKETS = ("thin", "thick_oct", "thick_octa")
THICK_BUCKETS = (("thick_oct", 0), ("thick_octa", 1))   # (bucket, dataset label)
SPACES = ("standard", "dino")
# names of the feature arrays in a real-feature file, by (space, is_volume)
FEATURE_KEYS = {("standard", False): "inception", ("dino", False): "custom_2d",
                ("standard", True): "r3d", ("dino", True): "custom_3d"}


class InceptionFeatures(torch.nn.Module):
    """InceptionV3 pool features (2048-d) of [B, 3, H, W] images in [0, 1] or [0, 255]."""

    def __init__(self):
        super().__init__()
        from torchvision.models import Inception_V3_Weights, inception_v3
        net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True, transform_input=False)
        net.fc = torch.nn.Identity()
        net.AuxLogits = None
        self.net = net.eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, x):
        x = x.float()
        if x.max() > 1.5:
            x = x / 255.0
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        return self.net((x - self.mean) / self.std).float()


class R3DFeatures(torch.nn.Module):
    """R3D-18 penultimate features (512-d) of [B, 3, T, H, W] clips in [0, 1] or [0, 255]."""

    def __init__(self):
        super().__init__()
        from torchvision.models.video import R3D_18_Weights, r3d_18
        net = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
        net.fc = torch.nn.Identity()
        self.net = net.eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.43216, 0.394666, 0.37645]).view(1, 3, 1, 1, 1))
        self.register_buffer("std", torch.tensor([0.22803, 0.22145, 0.216989]).view(1, 3, 1, 1, 1))

    @torch.no_grad()
    def forward(self, x):
        x = x.float()
        if x.max() > 1.5:
            x = x / 255.0
        x = F.interpolate(x, size=(16, 112, 112), mode="trilinear", align_corners=False)
        return self.net((x - self.mean) / self.std).float()


@torch.no_grad()
def dino_feature(encoder, x):
    """Mean of the teacher's normalized patch tokens; the 3D teacher takes the raw [B, 1, D, H, W] volume."""
    return encoder.forward_features(x).mean(dim=1).float()


def match_real_range(generated, real):
    """
    Map generated pixels from [-1, 1] to the value range of the real items they are compared with:
    [0, 1] when the real maximum is at most 1.1, else [0, 255]; unchanged if the real items have negative values.
    """
    real_min, real_max = float(real.min().item()), float(real.max().item())
    if real_min >= 0.0 and real_max <= 1.1:
        return (generated + 1.0) / 2.0
    if real_min >= 0.0:
        return (generated + 1.0) * 127.5
    return generated


class RunningStats:
    """Feature count, sum and sum of outer products, in float64 on the CPU."""

    def __init__(self, dim):
        self.dim = dim
        self.n = 0
        self.sum = torch.zeros(dim, dtype=torch.float64)
        self.sum_outer = torch.zeros((dim, dim), dtype=torch.float64)

    def update(self, feats):
        feats = feats.detach().to(dtype=torch.float64, device="cpu")
        if feats.ndim != 2 or feats.shape[1] != self.dim:
            raise ValueError(f"Feature shape {tuple(feats.shape)} does not match (*, {self.dim})")
        self.n += feats.shape[0]
        self.sum += feats.sum(dim=0)
        self.sum_outer += feats.t() @ feats

    def mean_cov(self):
        mean = self.sum / float(self.n)
        cov = (self.sum_outer - torch.outer(self.sum, self.sum) / float(self.n)) / float(self.n - 1)
        return mean, 0.5 * (cov + cov.t())


def symmetric_matrix_sqrt(mat):
    mat = 0.5 * (mat + mat.t())
    evals, evecs = torch.linalg.eigh(mat)
    return (evecs * torch.sqrt(torch.clamp(evals, min=0.0)).unsqueeze(0)) @ evecs.t()


def frechet_distance(mu1, cov1, mu2, cov2):
    mu1, mu2, cov1, cov2 = (t.to(torch.float64) for t in (mu1, mu2, cov1, cov2))
    diff = mu1 - mu2
    cov1_sqrt = symmetric_matrix_sqrt(cov1)
    middle_sqrt = symmetric_matrix_sqrt(cov1_sqrt @ cov2 @ cov1_sqrt)
    return float((diff.dot(diff) + torch.trace(cov1 + cov2 - 2.0 * middle_sqrt)).item())


def load_real_features(paths):
    """Real-set statistics, by space and group, from feature files written with --save-real-features."""
    stats = {space: {} for space in SPACES}
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        dims = {"inception": 2048, "custom_2d": int(payload["z_dim_2d"]),
                "r3d": 512, "custom_3d": int(payload["z_dim_3d"])}
        for is_volume, level in ((False, "features_2d"), (True, "features_3d")):
            for group, feats in payload.get(level, {}).items():
                if is_volume and group not in VOLUME_BUCKETS:
                    continue
                for space in SPACES:
                    key = FEATURE_KEYS[(space, is_volume)]
                    f = feats.get(key)
                    if torch.is_tensor(f) and f.ndim == 2 and f.shape[0] > 0 and f.shape[1] == dims[key]:
                        stats[space].setdefault(group, RunningStats(dims[key])).update(f.float())
    return stats


def init_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        # only feature statistics cross ranks; gloo keeps them on the CPU
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size, timeout=timedelta(hours=2))
    return rank, local_rank, world_size


def _all_keys(d, world_size):
    gathered = [None] * world_size
    dist.all_gather_object(gathered, sorted(d))
    return sorted(set(k for keys in gathered for k in keys))


def sync_stats(stats, dim_of, world_size):
    """Sum each group's statistics over the ranks; a group absent on a rank counts as empty there."""
    if world_size <= 1:
        return
    for key in _all_keys(stats, world_size):
        st = stats.setdefault(key, RunningStats(dim_of(key)))
        n = torch.tensor([st.n], dtype=torch.float64)
        dist.all_reduce(n, op=dist.ReduceOp.SUM)
        st.n = int(n.item())
        for name in ("sum", "sum_outer"):
            t = getattr(st, name).to(torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            setattr(st, name, t)


def sync_counts(counts, world_size):
    if world_size <= 1:
        return
    for key in _all_keys(counts, world_size):
        t = torch.tensor([counts.get(key, 0)], dtype=torch.long)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        counts[key] = int(t.item())


def batch_groups(batch):
    """(group, bucket, row indices) of a collated batch: 2D modalities by label, then thin, then thick OCT / OCTA."""
    groups = []
    b = batch["2d"]
    if b["raw"] is not None:
        for lbl in torch.unique(b["label"]).tolist():
            name = INT_TO_MODALITY.get(int(lbl), f"label_{int(lbl)}")
            groups.append((name, "2d", torch.where(b["label"] == lbl)[0]))
    if batch["3d_thin"]["raw"] is not None:
        groups.append(("thin", "3d_thin", torch.arange(batch["3d_thin"]["raw"].shape[0])))
    b = batch["3d_thick"]
    if b["raw"] is not None:
        for name, lbl in THICK_BUCKETS:
            groups.append((name, "3d_thick", torch.where(b["label"] == lbl)[0]))
    return groups


def parse_args():
    parser = argparse.ArgumentParser(description="FID / FVD of unconditional SynOphsis samples on the test tables.")
    parser.add_argument("--model-ckpt", type=str, required=True, help="SynOphsis checkpoint (its EMA weights are used).")
    parser.add_argument("--output-dir", type=str, required=True)

    parser.add_argument("--csv-path-3d", type=str, default=None, help="Thin OCT test table (see data/thin_oct.py).")
    parser.add_argument("--base-path", type=str, default=None, help="Root of the thin OCT DICOMs.")
    parser.add_argument("--csv-path-thick-aireadi", type=str, default=None, help="AI-READI retinal_octa test manifest (TSV).")
    parser.add_argument("--base-path-thick-aireadi", type=str, default=None, help="AI-READI dataset/ directory.")
    parser.add_argument("--csv-path-2d", type=str, default=None, help="2D image test table (see data/images_2d.py).")
    parser.add_argument("--data-root-2d", type=str, default=None, help="Root for relative 2D image paths.")
    parser.add_argument("--ckpt-path-2d", type=str, required=True, help="DINOv3 ViT-L/16 teacher for 2D images.")
    parser.add_argument("--ckpt-path-3d", type=str, required=True, help="DINOv3 ViT-L/16 teacher for volumes.")

    parser.add_argument("--model", type=str, default="SiT-B/2", choices=list(SiT_models.keys()))
    parser.add_argument("--num-classes", type=int, default=14)
    parser.add_argument("--encoder-depth", type=int, default=8)
    parser.add_argument("--resolution", type=int, choices=[256], default=256)
    parser.add_argument("--use-text", action="store_true", help="The checkpoint is text-conditioned (PubMedBERT).")
    parser.add_argument("--cross-attn-dim", type=int, default=1152)
    parser.add_argument("--fused-attn", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--qk-norm", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--mode", type=str, default="sde", choices=["ode", "sde"])
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--guidance-low", type=float, default=0.0)
    parser.add_argument("--guidance-high", type=float, default=1.0)
    parser.add_argument("--path-type", type=str, default="linear", choices=["linear", "cosine"])

    parser.add_argument("--batch-size", type=int, default=1, help="Volumes per batch.")
    parser.add_argument("--batch-size-2d", type=int, default=16, help="2D images per batch.")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-2d-per-mod", type=int, default=0, help="Evaluate at most this many images per 2D modality (0: all).")
    parser.add_argument("--max-3d-per-bucket", type=int, default=0, help="Evaluate at most this many volumes per bucket (0: all).")

    parser.add_argument("--real-features", type=str, action="append", default=None,
                        help="Real-set feature file from --save-real-features; repeat to combine files. "
                             "Real features are then not recomputed.")
    parser.add_argument("--save-real-features", action="store_true",
                        help="Write the real-set features to real_features_rank{R}.pt in --output-dir.")
    parser.add_argument("--save-samples", action="store_true",
                        help="Write the generated samples (float16, [-1, 1]) to generated_samples_rank{R}.pt.")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    rank, local_rank, world_size = init_distributed()
    if world_size > 1 and (args.max_2d_per_mod > 0 or args.max_3d_per_bucket > 0):
        raise ValueError("--max-2d-per-mod / --max-3d-per-bucket apply per process; subsample the test tables instead.")
    if args.real_features and args.save_real_features:
        raise ValueError("--save-real-features needs the real features to be computed; drop --real-features.")

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")

    dataset = OphthalmicUnifiedDataset(
        csv_path_thick_aireadi=args.csv_path_thick_aireadi, base_path_thick_aireadi=args.base_path_thick_aireadi,
        csv_path_3d=args.csv_path_3d, base_path=args.base_path,
        csv_path_2d=args.csv_path_2d, data_root_2d=args.data_root_2d,
        resolution=args.resolution, seed=args.seed, use_text=args.use_text, is_test=True,
    )
    indices = {"3d": [], "2d": []}
    start = 0
    for ds_type, ds_len in zip(dataset.dataset_types, dataset.lens):
        indices["2d" if ds_type == "2d" else "3d"].extend(range(start, start + ds_len))
        start += ds_len
    loaders = []
    for kind, batch_size in (("3d", args.batch_size), ("2d", args.batch_size_2d)):
        shard = indices[kind][rank::world_size]
        if shard:
            loaders.append(DataLoader(Subset(dataset, shard), batch_size=batch_size, shuffle=False,
                                      num_workers=args.num_workers, pin_memory=True, collate_fn=unified_collate_fn))

    encoder_2d, encoder_3d = load_encoders(args.ckpt_path_2d, args.ckpt_path_3d, device, args.resolution)
    z_dim_2d, z_dim_3d = encoder_2d.embed_dim, encoder_3d.embed_dim
    model = load_synophsis(args, device, teacher_dim=z_dim_2d)
    vae = load_vae(device)
    latents_scale, latents_bias = latent_scale_and_bias(device)
    text_encoder = MedicalTextEncoder(device=device) if args.use_text else None
    inception = InceptionFeatures().to(device).eval()
    r3d = R3DFeatures().to(device).eval()
    sampler = euler_maruyama_sampler if args.mode == "sde" else euler_sampler
    wrappers = {"2d": TwoDWrapper(model), "3d_thin": VolumeWrapper(model, "thin"),
                "3d_thick": VolumeWrapper(model, "thick")}
    latent_size = args.resolution // 8

    def dim_of(space, group):
        if space == "standard":
            return 512 if group in VOLUME_BUCKETS else 2048
        return z_dim_3d if group in VOLUME_BUCKETS else z_dim_2d

    real_precomputed = bool(args.real_features)
    real_stats = load_real_features(args.real_features) if real_precomputed else {space: {} for space in SPACES}
    fake_stats = {space: {} for space in SPACES}
    real_feats = defaultdict(list)
    samples = defaultdict(list)
    counts = {}

    total = sum(len(loader) for loader in loaders)
    pbar = tqdm(total=total, desc="Evaluating", disable=(rank != 0))
    with torch.no_grad():
        for loader in loaders:
            for batch in loader:
                pbar.update(1)
                for group, bucket, idx in batch_groups(batch):
                    cap = args.max_2d_per_mod if bucket == "2d" else args.max_3d_per_bucket
                    if cap > 0:
                        remain = cap - counts.get(group, 0)
                        if remain <= 0:
                            continue
                        idx = idx[:remain]
                    n = idx.numel()
                    if n == 0:
                        continue

                    b = batch[bucket]
                    real = b["raw"].to(device)[idx]
                    y = b["meta_label"].to(device)[idx]
                    masks = b["mask"].to(device)[idx] if (bucket != "2d" and b["mask"] is not None) else None
                    texts = b["text"] if b["text"] is not None else [""] * b["raw"].shape[0]
                    context, context_null = build_context(text_encoder, [texts[i] for i in idx.tolist()], device)

                    if bucket == "2d":
                        z = torch.randn((n, 4, latent_size, latent_size), device=device)
                    else:
                        z = torch.randn((n, 4, real.shape[2] // 3, latent_size, latent_size), device=device)
                    latents, _ = sampler(
                        args=args, model=wrappers[bucket], latents=z, y=y, masks=masks,
                        context=context, context_null=context_null, num_steps=args.num_steps, heun=False,
                        cfg_scale=args.cfg_scale, guidance_low=args.guidance_low, guidance_high=args.guidance_high,
                        path_type=args.path_type,
                    )

                    if bucket == "2d":
                        fake = decode_2d_latents(vae, latents, latents_scale, latents_bias)   # [n, 3, H, W]
                        fake_px = match_real_range(fake, real)
                        feats = {"fake": {"standard": inception(fake_px),
                                          "dino": dino_feature(encoder_2d, preprocess_raw_image(fake_px.float()))}}
                        if not real_precomputed:
                            feats["real"] = {"standard": inception(real),
                                             "dino": dino_feature(encoder_2d, preprocess_raw_image(real.float()))}
                    else:
                        fake = decode_3d_latents(vae, latents, latents_scale, latents_bias)   # [n, D/3, 3, H, W]
                        real_vid = real[:, 0].reshape(fake.shape)
                        fake_vid = match_real_range(fake, real_vid)
                        feats = {"fake": {"standard": r3d(fake_vid.permute(0, 2, 1, 3, 4)),
                                          "dino": dino_feature(encoder_3d, fake_vid.reshape(real.shape).float())}}
                        if not real_precomputed:
                            feats["real"] = {"standard": r3d(real_vid.permute(0, 2, 1, 3, 4)),
                                             "dino": dino_feature(encoder_3d, real.float())}

                    for space in SPACES:
                        fake_stats[space].setdefault(group, RunningStats(dim_of(space, group))).update(feats["fake"][space])
                        if not real_precomputed:
                            real_stats[space].setdefault(group, RunningStats(dim_of(space, group))).update(feats["real"][space])
                            if args.save_real_features:
                                key = FEATURE_KEYS[(space, group in VOLUME_BUCKETS)]
                                real_feats[(group, key)].append(feats["real"][space].cpu())
                    if args.save_samples:
                        samples[group].append(fake.cpu().half())
                    counts[group] = counts.get(group, 0) + n
    pbar.close()

    if args.save_real_features:
        payload = {"z_dim_2d": z_dim_2d, "z_dim_3d": z_dim_3d, "features_2d": {}, "features_3d": {}}
        for (group, key), fs in real_feats.items():
            level = "features_3d" if group in VOLUME_BUCKETS else "features_2d"
            payload[level].setdefault(group, {})[key] = torch.cat(fs)
        torch.save(payload, os.path.join(args.output_dir, f"real_features_rank{rank}.pt"))
    if args.save_samples:
        torch.save({k: torch.cat(v) for k, v in samples.items()},
                   os.path.join(args.output_dir, f"generated_samples_rank{rank}.pt"))

    for space in SPACES:
        sync_stats(fake_stats[space], lambda g: dim_of(space, g), world_size)
        if not real_precomputed:
            sync_stats(real_stats[space], lambda g: dim_of(space, g), world_size)
    sync_counts(counts, world_size)

    results = {}
    groups_2d = sorted(g for g in counts if g not in VOLUME_BUCKETS)
    groups_3d = [g for g in VOLUME_BUCKETS if g in counts]
    for metric, groups in (("fid_2d", groups_2d), ("fvd_3d", groups_3d)):
        for space in SPACES:
            real, fake = real_stats[space], fake_stats[space]
            results[f"{metric}_{space}"] = {
                g: frechet_distance(*real[g].mean_cov(), *fake[g].mean_cov())
                for g in groups if g in real and g in fake and real[g].n >= 2 and fake[g].n >= 2
            }
    results["counts"] = {"2d": {g: counts[g] for g in groups_2d}, "3d": {g: counts[g] for g in groups_3d}}
    results["settings"] = {
        "model_ckpt": args.model_ckpt, "model": args.model, "ckpt_path_2d": args.ckpt_path_2d,
        "ckpt_path_3d": args.ckpt_path_3d, "mode": args.mode, "num_steps": args.num_steps,
        "cfg_scale": args.cfg_scale, "seed": args.seed, "world_size": world_size, "batch_size": args.batch_size,
        "batch_size_2d": args.batch_size_2d, "max_2d_per_mod": args.max_2d_per_mod,
        "max_3d_per_bucket": args.max_3d_per_bucket, "real_features": args.real_features,
    }

    if rank == 0:
        out_json = os.path.join(args.output_dir, "uncond_metrics.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(json.dumps(results, indent=2))
        print(f"Saved {out_json}")

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
