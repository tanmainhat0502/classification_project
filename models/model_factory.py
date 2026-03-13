"""
Model Factory
=============
Central registry that maps model names to their concrete classes.
Use ``create_model()`` to instantiate any registered architecture by name.
"""

from models.resnet_model import ResNetModel
from models.efficientnet_model import EfficientNetModel

# ---- Registry --------------------------------------------------------- #
_MODEL_REGISTRY = {
    # ResNet family
    "resnet18": ResNetModel,
    "resnet50": ResNetModel,
    # EfficientNet family
    "efficientnet_b0": EfficientNetModel,
    "efficientnet_b2": EfficientNetModel,
}


def create_model(
    model_name: str,
    num_classes: int = 10,
    pretrained: bool = True,
):
    """
    Instantiate a model by its registered name.

    Args:
        model_name:  Key in the model registry (e.g. ``"resnet18"``).
        num_classes: Number of output classes.
        pretrained:  Whether to load ImageNet-pretrained weights.

    Returns:
        A ``BaseModel`` subclass instance.

    Raises:
        ValueError: If ``model_name`` is not in the registry.
    """
    if model_name not in _MODEL_REGISTRY:
        raise ValueError(
            f"Model '{model_name}' not found. "
            f"Available models: {list(_MODEL_REGISTRY.keys())}"
        )

    model_cls = _MODEL_REGISTRY[model_name]
    return model_cls(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
    )


def list_available_models():
    """Return the list of registered model names."""
    return list(_MODEL_REGISTRY.keys())
