#!/usr/bin/env bash
# Edit the four paths below, then `bash scripts/run_linear_imagefolder.sh`.

set -euo pipefail

WEIGHTS="/path/to/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
TRAIN_DIR="/path/to/data/train"
VAL_DIR="/path/to/data/val"
OUTPUT_DIR="/path/to/runs/dinov3_vitl16_linear"

mkdir -p "${OUTPUT_DIR}"

PYTHONPATH=${PWD} torchrun --nproc-per-node=1 \
    scripts/train_linear_imagefolder.py \
    --weights "${WEIGHTS}" \
    --train-dir "${TRAIN_DIR}" \
    --val-dir "${VAL_DIR}" \
    --output-dir "${OUTPUT_DIR}"
