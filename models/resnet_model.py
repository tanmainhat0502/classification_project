"""
ResNet Models
=============
Wraps torchvision ResNet variants (resnet18 / resnet50) via the BaseModel
interface. Supports ImageNet-pretrained weights with a swapped final FC layer.
"""

import torch
import torchvision.models as tv_models

from models.base_model import BaseModel


class ResNetModel(BaseModel):
    """ResNet-based classifier."""

    # Mapping of friendly names → torchvision constructors & weight enums
    _VARIANTS = {
        "resnet18": (tv_models.resnet18, tv_models.ResNet18_Weights.DEFAULT),
        "resnet50": (tv_models.resnet50, tv_models.ResNet50_Weights.DEFAULT),
    }

    def __init__(
        self,
        model_name: str = "resnet18",
        num_classes: int = 10,
        pretrained: bool = True,
    ) -> None:
        super().__init__(num_classes=num_classes, pretrained=pretrained)

        if model_name not in self._VARIANTS:
            raise ValueError(
                f"Unknown ResNet variant '{model_name}'. "
                f"Choose from: {list(self._VARIANTS.keys())}"
            )

        constructor, weights = self._VARIANTS[model_name]
        self.backbone = constructor(weights=weights if pretrained else None)

        # Replace the final fully-connected layer
        in_features = self.backbone.fc.in_features
        self.backbone.fc = torch.nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
