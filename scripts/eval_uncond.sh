#!/bin/bash
set -e
NPROC=${NPROC:-1}
export TORCH_HOME=${TORCH_HOME:-/path/to/torch_cache}

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --nproc_per_node=$NPROC"; else LAUNCH=python; fi

$LAUNCH evaluate_uncond.py \
  --model-ckpt /path/to/synophsis_b.pt \
  --model SiT-B/2 --encoder-depth 8 --num-classes 14 --use-text --cross-attn-dim 1152 \
  --ckpt-path-2d /path/to/dinov3_2d/teacher_checkpoint.pth \
  --ckpt-path-3d /path/to/dinov3_3d/teacher_checkpoint.pth \
  --csv-path-3d /path/to/thin_oct_test.csv --base-path /path/to/thin_oct_dicoms/ \
  --csv-path-thick-aireadi /path/to/AI-READI/dataset/retinal_octa/manifest_test.tsv \
  --base-path-thick-aireadi /path/to/AI-READI/dataset/ \
  --mode sde --num-steps 100 --cfg-scale 1.0 --seed 0 --batch-size 1 \
  --output-dir /path/to/eval/uncond_3d

$LAUNCH evaluate_uncond.py \
  --model-ckpt /path/to/synophsis_b.pt \
  --model SiT-B/2 --encoder-depth 8 --num-classes 14 --use-text --cross-attn-dim 1152 \
  --ckpt-path-2d /path/to/dinov3_2d/teacher_checkpoint.pth \
  --ckpt-path-3d /path/to/dinov3_3d/teacher_checkpoint.pth \
  --csv-path-2d /path/to/images_2d_test.csv \
  --mode sde --num-steps 100 --cfg-scale 1.0 --seed 0 --batch-size-2d 16 \
  --output-dir /path/to/eval/uncond_2d
