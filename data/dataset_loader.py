"""
Dataset Loader
==============
Provides a custom PyTorch Dataset for the animal image classification task
and helper functions to build DataLoaders with train / val / test splits.
"""

import os
from typing import Dict, List, Tuple, Optional

from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms


# ------------------------------------------------------------------ #
#  Custom Dataset                                                      #
# ------------------------------------------------------------------ #
class AnimalDataset(Dataset):
    """
    Reads images from a folder-per-class directory layout.

    Expected structure:
        root_dir/
            cane/
            cavallo/
            ...
    """

    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(
        self,
        root_dir: str,
        transform: Optional[transforms.Compose] = None,
        class_names: Optional[List[str]] = None,
    ) -> None:
        """
        Args:
            root_dir:    Path to the dataset root directory.
            transform:   torchvision transforms to apply to each image.
            class_names: Explicit list of class folder names (sorted
                         alphabetically if not supplied).
        """
        self.root_dir = root_dir
        self.transform = transform

        # Resolve class names & build label map
        if class_names is None:
            class_names = sorted(
                d for d in os.listdir(root_dir)
                if os.path.isdir(os.path.join(root_dir, d))
            )
        self.class_names = class_names
        self.class_to_idx: Dict[str, int] = {
            name: idx for idx, name in enumerate(class_names)
        }

        # Collect (image_path, label) pairs
        self.samples: List[Tuple[str, int]] = []
        for cls_name in self.class_names:
            cls_dir = os.path.join(root_dir, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            for fname in sorted(os.listdir(cls_dir)):
                ext = os.path.splitext(fname)[1].lower()
                if ext in self.SUPPORTED_EXTENSIONS:
                    self.samples.append(
                        (os.path.join(cls_dir, fname), self.class_to_idx[cls_name])
                    )

    # ----- Dataset interface ----- #

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# ------------------------------------------------------------------ #
#  Transform helpers                                                   #
# ------------------------------------------------------------------ #

def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    """Data augmentation pipeline for training."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_val_transforms(image_size: int = 224) -> transforms.Compose:
    """Deterministic pipeline for validation / test."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ------------------------------------------------------------------ #
#  DataLoader builder                                                  #
# ------------------------------------------------------------------ #

def create_dataloaders(
    cfg: dict,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build training, validation, and test DataLoaders from the config dict.

    Args:
        cfg: Parsed YAML configuration dictionary.

    Returns:
        (train_loader, val_loader, test_loader)
    """
    data_cfg = cfg["data"]
    image_size = data_cfg.get("image_size", 224)
    batch_size = cfg["training"]["batch_size"]

    # Build the full dataset (no transform yet – we split first, then wrap)
    full_dataset = AnimalDataset(
        root_dir=data_cfg["root_dir"],
        class_names=cfg.get("classes"),
    )

    total = len(full_dataset)
    train_len = int(total * data_cfg["train_split"])
    val_len = int(total * data_cfg["val_split"])
    test_len = total - train_len - val_len

    train_set, val_set, test_set = random_split(
        full_dataset, [train_len, val_len, test_len]
    )

    # Wrap subsets with appropriate transforms
    train_set.dataset = _TransformWrapper(train_set.dataset, get_train_transforms(image_size))
    val_set.dataset = _TransformWrapper(val_set.dataset, get_val_transforms(image_size))
    test_set.dataset = _TransformWrapper(test_set.dataset, get_val_transforms(image_size))

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=data_cfg.get("num_workers", 4),
        pin_memory=data_cfg.get("pin_memory", True),
    )

    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader


# ------------------------------------------------------------------ #
#  Internal helper                                                     #
# ------------------------------------------------------------------ #

class _TransformWrapper:
    """
    Lightweight wrapper that applies a *different* transform to an
    existing dataset without copying data.  Necessary because
    ``random_split`` returns Subset objects that share the parent dataset.
    """

    def __init__(self, dataset: AnimalDataset, transform: transforms.Compose):
        self._dataset = dataset
        self.transform = transform
        # Forward attributes so that Subset still works
        self.samples = dataset.samples
        self.class_names = dataset.class_names
        self.class_to_idx = dataset.class_to_idx

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, idx):
        img_path, label = self._dataset.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label
