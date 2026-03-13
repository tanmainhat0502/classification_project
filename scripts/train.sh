#!/usr/bin/env bash
# ============================================================
# train.sh — Launch model training with default configuration
# ============================================================
# Usage:
#   bash scripts/train.sh
#   bash scripts/train.sh resnet50 50
# ============================================================

set -euo pipefail

# Resolve project root (one level up from scripts/)
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

# Defaults (overridable via positional args)
MODEL="${1:-resnet18}"
EPOCHS="${2:-30}"
CONFIG="${3:-configs/config.yaml}"

echo "============================================"
echo "  Animal Classification — Training"
echo "============================================"
echo "  Model  : $MODEL"
echo "  Epochs : $EPOCHS"
echo "  Config : $CONFIG"
echo "============================================"

python train.py \
    --config "$CONFIG" \
    --model "$MODEL" \
    --epochs "$EPOCHS"
