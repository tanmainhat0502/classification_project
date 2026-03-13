"""
evaluate.py — Entry Point for Model Evaluation
===============================================
Usage:
    python evaluate.py --config configs/config.yaml --checkpoint outputs/checkpoints/best_model.pth
"""

import argparse

import yaml
import torch

from data.dataset_loader import create_dataloaders
from models.model_factory import create_model
from trainers.trainer import Trainer
from utils.logger import setup_logger
from utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Animal Image Classification — Evaluation Script",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/checkpoints/best_model.pth",
        help="Path to the saved model checkpoint.",
    )
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))

    logger = setup_logger(
        name="evaluate",
        log_dir=cfg["output"].get("log_dir", "outputs/logs"),
    )
    logger.info("=" * 60)
    logger.info("  Animal Classification — Evaluation")
    logger.info("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device     : {device}")

    # ---- Data -------------------------------------------------------- #
    _, _, test_loader = create_dataloaders(cfg)
    logger.info(f"Test set   : {len(test_loader.dataset)} samples")

    # ---- Model ------------------------------------------------------- #
    model = create_model(
        model_name=cfg["model"]["name"],
        num_classes=cfg["model"]["num_classes"],
        pretrained=False,  # weights come from checkpoint
    )

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info(
        f"Loaded checkpoint: {args.checkpoint}  "
        f"(epoch {checkpoint.get('epoch', '?')}, "
        f"val_acc {checkpoint.get('val_acc', '?'):.2f}%)"
    )

    # ---- Evaluate ---------------------------------------------------- #
    trainer = Trainer(
        model=model,
        train_loader=test_loader,   # placeholder, not used in evaluate()
        val_loader=test_loader,     # placeholder, not used in evaluate()
        cfg=cfg,
        device=device,
    )
    results = trainer.evaluate(test_loader)

    # ---- Report ------------------------------------------------------ #
    logger.info(f"Test Loss     : {results['test_loss']:.4f}")
    logger.info(f"Test Accuracy : {results['test_acc']:.2f}%")
    logger.info("Per-class accuracy:")
    for cls_name, acc in results["per_class_acc"].items():
        logger.info(f"  {cls_name:<15s} : {acc:.2f}%")

    logger.info("Evaluation complete ✓")


if __name__ == "__main__":
    main()
