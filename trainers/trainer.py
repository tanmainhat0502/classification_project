"""
Trainer
=======
Encapsulates the full training and validation loop, including:
  • optimizer & scheduler construction
  • epoch-level train / validate methods
  • checkpoint saving  (best model + periodic)
  • structured logging
"""

import os
import time
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.logger import setup_logger


class Trainer:
    """Handles model training, validation, and checkpoint management."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: dict,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.device = device

        training_cfg = cfg["training"]
        output_cfg = cfg["output"]

        # --- Loss ---
        self.criterion = nn.CrossEntropyLoss()

        # --- Optimizer ---
        optimizer_name = training_cfg.get("optimizer", "adam").lower()
        if optimizer_name == "adam":
            self.optimizer = torch.optim.Adam(
                model.parameters(),
                lr=training_cfg["learning_rate"],
                weight_decay=training_cfg.get("weight_decay", 0.0),
            )
        elif optimizer_name == "sgd":
            self.optimizer = torch.optim.SGD(
                model.parameters(),
                lr=training_cfg["learning_rate"],
                momentum=0.9,
                weight_decay=training_cfg.get("weight_decay", 0.0),
            )
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")

        # --- Scheduler ---
        scheduler_name = training_cfg.get("scheduler", "cosine").lower()
        if scheduler_name == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=training_cfg["epochs"]
            )
        elif scheduler_name == "step":
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=training_cfg.get("step_size", 10),
                gamma=training_cfg.get("gamma", 0.1),
            )
        else:
            raise ValueError(f"Unsupported scheduler: {scheduler_name}")

        # --- Checkpointing ---
        self.checkpoint_dir = output_cfg.get("checkpoint_dir", "outputs/checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.save_best_only = output_cfg.get("save_best_only", True)
        self.best_val_acc = 0.0

        # --- Logger ---
        self.logger = setup_logger(
            name="trainer",
            log_dir=output_cfg.get("log_dir", "outputs/logs"),
        )

    # ------------------------------------------------------------------ #
    #  Training loop                                                       #
    # ------------------------------------------------------------------ #

    def train(self, epochs: int) -> None:
        """Run the full training loop for ``epochs`` epochs."""
        self.logger.info(f"Starting training for {epochs} epochs on {self.device}")
        self.logger.info(
            f"Model parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}"
        )

        for epoch in range(1, epochs + 1):
            epoch_start = time.time()

            train_loss, train_acc = self._train_one_epoch(epoch)
            val_loss, val_acc = self._validate(epoch)

            self.scheduler.step()

            elapsed = time.time() - epoch_start
            lr = self.optimizer.param_groups[0]["lr"]

            self.logger.info(
                f"Epoch [{epoch}/{epochs}]  "
                f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.2f}%  |  "
                f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.2f}%  |  "
                f"LR: {lr:.6f}  Time: {elapsed:.1f}s"
            )

            # --- Save checkpoint ---
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
            self._save_checkpoint(epoch, val_acc, is_best)

        self.logger.info(
            f"Training complete. Best validation accuracy: {self.best_val_acc:.2f}%"
        )

    # ------------------------------------------------------------------ #
    #  Single-epoch helpers                                                #
    # ------------------------------------------------------------------ #

    def _train_one_epoch(self, epoch: int):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (images, labels) in enumerate(self.train_loader):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / total
        epoch_acc = 100.0 * correct / total
        return epoch_loss, epoch_acc

    @torch.no_grad()
    def _validate(self, epoch: int):
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in self.val_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / total
        epoch_acc = 100.0 * correct / total
        return epoch_loss, epoch_acc

    # ------------------------------------------------------------------ #
    #  Checkpoint helpers                                                  #
    # ------------------------------------------------------------------ #

    def _save_checkpoint(
        self, epoch: int, val_acc: float, is_best: bool
    ) -> None:
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "val_acc": val_acc,
            "best_val_acc": self.best_val_acc,
        }

        if is_best:
            path = os.path.join(self.checkpoint_dir, "best_model.pth")
            torch.save(state, path)
            self.logger.info(f"  ✓ Saved best model checkpoint (acc={val_acc:.2f}%)")

        if not self.save_best_only:
            path = os.path.join(self.checkpoint_dir, f"checkpoint_epoch_{epoch}.pth")
            torch.save(state, path)

    # ------------------------------------------------------------------ #
    #  Evaluation (called from evaluate.py)                                #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def evaluate(self, test_loader: DataLoader) -> dict:
        """
        Evaluate the model on a test set.

        Returns:
            dict with keys ``test_loss``, ``test_acc``, ``per_class_acc``.
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        # Per-class tracking
        num_classes = self.cfg["model"]["num_classes"]
        class_correct = [0] * num_classes
        class_total = [0] * num_classes

        for images, labels in test_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            for i in range(labels.size(0)):
                lbl = labels[i].item()
                class_total[lbl] += 1
                class_correct[lbl] += (predicted[i] == lbl).item()

        test_loss = running_loss / total
        test_acc = 100.0 * correct / total

        per_class = {}
        class_names = self.cfg.get("classes", [str(i) for i in range(num_classes)])
        for idx, name in enumerate(class_names):
            if class_total[idx] > 0:
                per_class[name] = 100.0 * class_correct[idx] / class_total[idx]
            else:
                per_class[name] = 0.0

        return {
            "test_loss": test_loss,
            "test_acc": test_acc,
            "per_class_acc": per_class,
        }
