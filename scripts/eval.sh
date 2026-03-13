#!/usr/bin/env bash
# ============================================================
# eval.sh — Evaluate a trained model on the test set
# ============================================================
# Usage:
#   bash scripts/eval.sh
#   bash scripts/eval.sh outputs/checkpoints/best_model.pth
# ============================================================

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

CHECKPOINT="${1:-outputs/checkpoints/best_model.pth}"
CONFIG="${2:-configs/config.yaml}"

echo "============================================"
echo "  Animal Classification — Evaluation"
echo "============================================"
echo "  Checkpoint : $CHECKPOINT"
echo "  Config     : $CONFIG"
echo "============================================"

python evaluate.py \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT"
