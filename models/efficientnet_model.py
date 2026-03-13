"""
EfficientNet Models
===================
Wraps torchvision EfficientNet variants (b0 / b2) via the BaseModel
interface. Supports ImageNet-pretrained weights with a swapped classifier head.
"""

import torch
import torchvision.models as tv_models

from models.base_model import BaseModel


class EfficientNetModel(BaseModel):
    """EfficientNet-based classifier."""

    _VARIANTS = {
        "efficientnet_b0": (
            tv_models.efficientnet_b0,
            tv_models.EfficientNet_B0_Weights.DEFAULT,
        ),
        "efficientnet_b2": (
            tv_models.efficientnet_b2,
            tv_models.EfficientNet_B2_Weights.DEFAULT,
        ),
    }

    def __init__(
        self,
        model_name: str = "efficientnet_b0",
        num_classes: int = 10,
        pretrained: bool = True,
    ) -> None:
        super().__init__(num_classes=num_classes, pretrained=pretrained)

        if model_name not in self._VARIANTS:
            raise ValueError(
                f"Unknown EfficientNet variant '{model_name}'. "
                f"Choose from: {list(self._VARIANTS.keys())}"
            )

        constructor, weights = self._VARIANTS[model_name]
        self.backbone = constructor(weights=weights if pretrained else None)

        # Replace the classifier head
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier[1] = torch.nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
