#!/usr/bin/env bash
# ============================================================
# infer.sh — Run inference on a single image
# ============================================================
# Usage:
#   bash scripts/infer.sh path/to/image.jpg
#   bash scripts/infer.sh path/to/image.jpg outputs/checkpoints/best_model.pth
# ============================================================

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

IMAGE_PATH="${1:?Usage: bash scripts/infer.sh <image_path> [checkpoint_path]}"
CHECKPOINT="${2:-outputs/checkpoints/best_model.pth}"
CONFIG="${3:-configs/config.yaml}"

echo "============================================"
echo "  Animal Classification — Inference"
echo "============================================"
echo "  Image      : $IMAGE_PATH"
echo "  Checkpoint : $CHECKPOINT"
echo "  Config     : $CONFIG"
echo "============================================"

python infer.py \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --image "$IMAGE_PATH"
