"""Generate the missing images of image sets with a 2D-to-2D SynOphsis (a fine-tuned run: args.json and checkpoints/).

For every set, the images whose modality or device matches a --given pattern are the conditions and every other image type of
the set is generated, all jointly (Euler ODE on the linear interpolant, conditions kept clean). Conditions are encoded with the
VAE posterior mean. The generated images are written as PNG to <out>/<set_id>/<modality>_<device>_<view>.png, with the
conditions and the real targets next to them (cond_*.png, real_*.png) when --save-real is given.

  python generate_cross2d.py --run exps/cross2d --step 20000 --csv sets.csv --image-root /data --split test \
      --given Aurora --out samples/aurora_to_all
"""
import argparse
import json
import os
import types

import numpy as np
import torch
from PIL import Image

from cross2d.data import _matches, load_image, read_table
from cross2d.model import setup_model
from vae import LATENT_SCALE, encode_moments, load_vae


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', required=True, help='folder of a 2D-to-2D fine-tuning run (holds args.json and checkpoints/)')
    ap.add_argument('--step', type=int, default=None, help='checkpoint step (default: the latest)')
    ap.add_argument('--csv', required=True)
    ap.add_argument('--image-root', default='')
    ap.add_argument('--split', default='test')
    ap.add_argument('--given', action='append', required=True, help='label pattern of the condition images (modality or device)')
    ap.add_argument('--sets', nargs='*', default=None, help='set ids (default: every set of the split)')
    ap.add_argument('--steps', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--save-real', action='store_true')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_args = types.SimpleNamespace(**json.load(open(f'{a.run}/args.json')))
    model, labels = setup_model(train_args, device)
    ckpts = sorted(os.listdir(f'{a.run}/checkpoints'))
    name = f'{a.step:07d}.pt' if a.step else ckpts[-1]
    state = torch.load(f'{a.run}/checkpoints/{name}', map_location='cpu', weights_only=False)
    params = dict(model.named_parameters())
    for k, v in state['ema'].items():
        params[k].data.copy_(v.to(device))
    model.eval()
    vae = load_vae(device)
    t = read_table(a.csv, a.split)
    sets = a.sets or sorted(t.set_id.unique())
    g = torch.Generator(device=device).manual_seed(a.seed)
    for sid in sets:
        rows = t[t.set_id == str(sid)].drop_duplicates('type')
        lab = [{str(r[k]) for k in ('modality', 'device') if k in rows.columns and isinstance(r[k], str)} for _, r in rows.iterrows()]
        obs = torch.tensor([any(_matches(l, p) for p in a.given) for l in lab], device=device)
        if not obs.any() or obs.all():
            print(f'{sid}: skipped (no condition or nothing to generate)')
            continue
        img = torch.from_numpy(np.stack([load_image(os.path.join(a.image_root, p)) for p in rows['path']])).to(device)
        meta = torch.tensor([labels.meta(r) for _, r in rows.iterrows()], dtype=torch.float32, device=device)[None]
        n = len(rows)
        x = torch.randn(1, n, 4, 32, 32, device=device, generator=g)
        x[0, obs] = encode_moments(vae, img[obs].permute(0, 3, 1, 2).float()).chunk(2, 1)[0] * LATENT_SCALE
        valid = torch.ones(1, n, dtype=torch.bool, device=device)
        ts = torch.linspace(1, 0, a.steps + 1, device=device)
        gen = (~obs).view(1, n, 1, 1, 1)
        for i in range(a.steps):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                v, _ = model(x, ts[i].expand(1), meta, obs[None], valid)
            x = torch.where(gen, x - (ts[i] - ts[i + 1]) * v.float(), x)
        dec = vae.decode(x[0, ~obs] / LATENT_SCALE).sample.float().clamp(-1, 1)
        out = ((dec + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        os.makedirs(f'{a.out}/{sid}', exist_ok=True)
        names = [r['type'].replace('|', '_').strip('_') for _, r in rows.iterrows()]
        for k, j in enumerate(torch.nonzero(~obs).flatten().tolist()):
            Image.fromarray(out[k]).save(f'{a.out}/{sid}/{names[j]}.png')
        if a.save_real:
            for j in range(n):
                Image.fromarray(img[j].cpu().numpy()).save(f'{a.out}/{sid}/{"cond" if obs[j] else "real"}_{names[j]}.png')
        print(f'{sid}: {int(obs.sum())} given, {int((~obs).sum())} generated')


if __name__ == '__main__':
    main()
