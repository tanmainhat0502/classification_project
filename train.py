"""
train.py — Entry Point for Model Training
==========================================
Usage:
    python train.py --config configs/config.yaml --model resnet18 --epochs 30
"""

import argparse
import sys

import yaml
import torch

from data.dataset_loader import create_dataloaders
from models.model_factory import create_model, list_available_models
from trainers.trainer import Trainer
from utils.logger import setup_logger
from utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Animal Image Classification — Training Script",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Model architecture to use. Available: {list_available_models()}",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (overrides config).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size (overrides config).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (overrides config).",
    )
    return parser.parse_args()


def load_config(path: str) -> dict:
    """Load and return the YAML configuration as a dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    args = parse_args()

    # ---- Load config ------------------------------------------------- #
    cfg = load_config(args.config)

    # ---- CLI overrides ----------------------------------------------- #
    if args.model:
        cfg["model"]["name"] = args.model
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size
    if args.lr:
        cfg["training"]["learning_rate"] = args.lr

    # ---- Reproducibility --------------------------------------------- #
    set_seed(cfg.get("seed", 42))

    # ---- Logger ------------------------------------------------------ #
    logger = setup_logger(
        name="train",
        log_dir=cfg["output"].get("log_dir", "outputs/logs"),
    )
    logger.info("=" * 60)
    logger.info("  Animal Classification — Training")
    logger.info("=" * 60)
    logger.info(f"Config file  : {args.config}")
    logger.info(f"Model        : {cfg['model']['name']}")
    logger.info(f"Epochs       : {cfg['training']['epochs']}")
    logger.info(f"Batch size   : {cfg['training']['batch_size']}")
    logger.info(f"Learning rate: {cfg['training']['learning_rate']}")

    # ---- Device ------------------------------------------------------ #
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device       : {device}")
    if device.type == "cuda":
        logger.info(f"GPU          : {torch.cuda.get_device_name(0)}")

    # ---- Data -------------------------------------------------------- #
    logger.info("Loading dataset …")
    train_loader, val_loader, _ = create_dataloaders(cfg)
    logger.info(
        f"Dataset split → train: {len(train_loader.dataset)} | "
        f"val: {len(val_loader.dataset)}"
    )

    # ---- Model ------------------------------------------------------- #
    model = create_model(
        model_name=cfg["model"]["name"],
        num_classes=cfg["model"]["num_classes"],
        pretrained=cfg["model"].get("pretrained", True),
    )
    logger.info(
        f"Model created: {cfg['model']['name']}  "
        f"({model.get_num_parameters():,} trainable params)"
    )

    # ---- Train ------------------------------------------------------- #
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        device=device,
    )
    trainer.train(epochs=cfg["training"]["epochs"])

    logger.info("Done ✓")


if __name__ == "__main__":
    main()
