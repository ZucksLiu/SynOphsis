"""Smoke tests: the code runs end to end on random data. They do not check results.

  python tests/test_smoke.py              (CPU or one GPU; a few minutes on a CPU)

The 2D-to-2D test downloads the Stable Diffusion VAE (stabilityai/sd-vae-ft-mse) on first use; set HF_HOME to reuse a
cache. No checkpoint and no real data are needed: the models are randomly initialised.
"""
import os
import subprocess
import sys
import tempfile
import time
import types

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
results = []


def check(name, fn):
    t = time.time()
    try:
        info = fn()
        results.append((name, 'PASS', f'{time.time() - t:.1f}s {info or ""}'))
    except Exception as ex:  # noqa: BLE001
        results.append((name, 'FAIL', f'{type(ex).__name__}: {str(ex)[:300]}'))


def small_model():
    from models.synophsis import SiT_models
    torch.manual_seed(0)
    return SiT_models['SiT-B/2'](input_size=32, num_classes=14, use_cfg=True, z_dims_2d=[1024], z_dims_3d=[1024], encoder_depth=4,
                                 text_embed_dim=768, cross_attn_dim=1152, fused_attn=True, qk_norm=False)


def joint_inputs(B=2):
    g = torch.Generator().manual_seed(1)

    def r(*s):
        return torch.randn(*s, generator=g)
    y = torch.tensor([[0, 1, 1, 0, 2, 3, 1, 0, 0.0, 1.0], [1, 0, 1, 0, 0, 0, 0, 1, 0.1, 0.9]])
    return {'x_thin': r(B, 4, 20, 32, 32), 't_thin': torch.rand(B, generator=g), 'y_thin': y, 'mask_thin': torch.ones(B, 20),
            'context_thin': r(B, 77, 768), 'cond_imgs_thin': [r(B, 4, 32, 32)], 'cond_mods_thin': [torch.tensor([2, 3])],
            'paired_2d_inpaint_mask_thin': torch.tensor([0., 1.]),
            'x_thick': r(B, 4, 80, 32, 32), 't_thick': torch.rand(B, generator=g), 'y_thick': y, 'mask_thick': torch.ones(B, 80),
            'context_thick': r(B, 77, 768), 'cond_imgs_thick': [r(B, 4, 32, 32)], 'cond_mods_thick': [torch.tensor([2, 13])],
            'paired_2d_inpaint_mask_thick': torch.tensor([1., 0.]),
            'x_2d': r(B, 4, 32, 32), 't_2d': torch.rand(B, generator=g), 'y_2d': y, 'context_2d': r(B, 77, 768)}


def test_model():
    m = small_model()
    out = m(joint_inputs())
    loss = sum(o.float().pow(2).mean() for o in out[:5])
    loss.backward()
    assert torch.isfinite(loss)
    return f'{sum(p.numel() for p in m.parameters()) / 1e6:.0f}M params; thick / thin / paired / 2D outputs {[tuple(o.shape) for o in out[:5]]}'


def test_sampler():
    from generation import TwoDWrapper
    from samplers import euler_sampler
    m = small_model().eval()
    y = torch.tensor([[3, 0, 4, 0, 3, 4, 2, 0, 0.0, 1.0]])
    with torch.no_grad():
        z = euler_sampler(types.SimpleNamespace(num_classes=14), TwoDWrapper(m), torch.randn(1, 4, 32, 32), y,
                          context=torch.randn(1, 77, 768), context_null=torch.zeros(1, 77, 768), num_steps=2)
    z = z[0] if isinstance(z, (tuple, list)) else z
    assert torch.isfinite(z).all()
    return f'2D sample {tuple(z.shape)}'


def test_metrics():
    from evaluate_cond import d_lpips, psnr, ssim
    g = torch.Generator().manual_seed(0)
    a = torch.rand(4, 3, 64, 64, generator=g)                        # [N, C, H, W] in [0, 1]
    b = (a + 0.05 * torch.randn(a.shape, generator=g)).clamp(0, 1)
    f = torch.randn(4, 1024, generator=g)                              # mean-pooled DINOv3 features
    p, s_, d = psnr(b, a).mean(), ssim(b, a).mean(), d_lpips(f + 0.01 * torch.randn(f.shape, generator=g), f).mean()
    assert 20 < p < 40 and 0 < s_ <= 1 and d > 0, (p, s_, d)
    return f'PSNR {float(p):.2f}, SSIM {float(s_):.3f}, D-LPIPS {float(d):.3f} on a noisy copy'


def test_cross2d():
    from PIL import Image
    d = tempfile.mkdtemp(prefix='synophsis_cross2d_')
    rows = ['set_id,path,modality,device,fov,split']
    rng = np.random.default_rng(0)
    for s in range(3):
        for mod, dev in (('cfp', 'Maestro2'), ('ir', 'Spectralis'), ('octa_enface', 'Cirrus')):
            p = f'{s}_{mod}.png'
            Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)).save(f'{d}/{p}')
            rows.append(f'{s},{p},{mod},{dev},6x6,{"train" if s < 2 else "test"}')
    open(f'{d}/sets.csv', 'w').write('\n'.join(rows) + '\n')
    import json, types
    import torch
    from cross2d.model import setup_model
    os.makedirs(f'{d}/run/checkpoints')                              # a run folder as a fine-tuning writes it, untrained
    targs = {'model': 'SiT-B/2', 'encoder_depth': 4, 'model_ckpt': None, 'lora_rank': 4, 'new_label': ['device:Aurora=unk']}
    json.dump(targs, open(f'{d}/run/args.json', 'w'))
    model, _ = setup_model(types.SimpleNamespace(**targs), torch.device('cpu'))
    torch.save({'ema': {k: p.detach() for k, p in model.named_parameters() if p.requires_grad}}, f'{d}/run/checkpoints/0000002.pt')
    env = dict(os.environ, PYTHONPATH=ROOT)
    g = subprocess.run([sys.executable, f'{ROOT}/generate_cross2d.py', '--run', f'{d}/run', '--csv', f'{d}/sets.csv', '--image-root', d,
                        '--split', 'test', '--given', 'cfp', '--steps', '2', '--out', f'{d}/gen'], capture_output=True, text=True, env=env,
                       cwd=ROOT, timeout=1800)
    assert g.returncode == 0, g.stderr.strip().splitlines()[-1]
    made = sorted(os.listdir(f'{d}/gen/2'))
    assert len(made) == 2, made
    return f'generated {made} from the CFP with an untrained 2D-to-2D model (in {d})'


if __name__ == '__main__':
    check('model forward + backward', test_model)
    check('2D sampler', test_sampler)
    check('metrics', test_metrics)
    check('2D-to-2D generate', test_cross2d)
    for r in results:
        print(f'{r[1]}  {r[0]}: {r[2]}')
    sys.exit(0 if all(r[1] == 'PASS' for r in results) else 1)
