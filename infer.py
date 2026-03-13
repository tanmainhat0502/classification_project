"""
infer.py — Single Image Inference
==================================
Usage:
    python infer.py --config configs/config.yaml --checkpoint outputs/checkpoints/best_model.pth --image path/to/image.jpg
"""

import argparse

import yaml
import torch
from PIL import Image

from data.dataset_loader import get_val_transforms
from models.model_factory import create_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Animal Image Classification — Inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best_model.pth")
    parser.add_argument("--image", type=str, required=True, help="Path to the input image.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Model ------------------------------------------------------- #
    model = create_model(
        model_name=cfg["model"]["name"],
        num_classes=cfg["model"]["num_classes"],
        pretrained=False,
    )
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # ---- Pre-process ------------------------------------------------- #
    transform = get_val_transforms(cfg["data"].get("image_size", 224))
    image = Image.open(args.image).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    # ---- Predict ----------------------------------------------------- #
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted = probs.max(1)

    class_names = cfg.get("classes", [str(i) for i in range(cfg["model"]["num_classes"])])
    predicted_class = class_names[predicted.item()]

    print(f"\n{'='*40}")
    print(f"  Image      : {args.image}")
    print(f"  Prediction : {predicted_class}")
    print(f"  Confidence : {confidence.item() * 100:.2f}%")
    print(f"{'='*40}")

    # Show top-3 predictions
    top3_probs, top3_indices = probs.topk(3, dim=1)
    print("\n  Top-3 predictions:")
    for i in range(3):
        cls = class_names[top3_indices[0][i].item()]
        prob = top3_probs[0][i].item() * 100
        print(f"    {i+1}. {cls:<15s} {prob:.2f}%")
    print()


if __name__ == "__main__":
    main()
