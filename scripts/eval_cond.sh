#!/bin/bash
set -e
NPROC=${NPROC:-1}

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --nproc_per_node=$NPROC"; else LAUNCH=python; fi

$LAUNCH evaluate_cond.py \
  --model-ckpt /path/to/synophsis_b_cond.pt \
  --model SiT-B/2 --encoder-depth 4 --num-classes 14 --use-text --cross-attn-dim 1152 \
  --ckpt-path-2d /path/to/dinov3_2d/teacher_checkpoint.pth \
  --ckpt-path-3d /path/to/dinov3_3d/teacher_checkpoint.pth \
  --csv-path-3d /path/to/thin_oct_test.csv --base-path /path/to/thin_oct_dicoms/ \
  --csv-path-thick-aireadi /path/to/AI-READI/dataset/retinal_octa/manifest_test.tsv \
  --base-path-thick-aireadi /path/to/AI-READI/dataset/ \
  --buckets thin,thick_oct,thick_octa --conditions "Mid,Span,First,Last,2D,2D+Mid,2D+Sparse" \
  --mode sde --num-steps 100 --cfg-scale 1.0 --seed 0 \
  --output-dir /path/to/eval/cond
