"""
Base Model
==========
Abstract base class that every model in the project must subclass.
Enforces a consistent interface for the model factory.
"""

from abc import ABC, abstractmethod

import torch.nn as nn


class BaseModel(ABC, nn.Module):
    """Abstract base class for all classification models."""

    def __init__(self, num_classes: int, pretrained: bool = True) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.pretrained = pretrained

    @abstractmethod
    def forward(self, x):
        """Forward pass — must be implemented by every subclass."""
        ...

    def get_num_parameters(self) -> int:
        """Return total number of learnable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
