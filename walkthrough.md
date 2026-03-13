# Animal Classification — Project Walkthrough

## What Was Built

A **production-ready PyTorch image classification project** for 10 animal classes, following clean ML engineering practices.

## Final Project Tree

```
Animal_project/
├── configs/config.yaml              # All hyperparameters & paths
├── data/dataset_loader.py           # Dataset + DataLoader + augmentations
├── models/
│   ├── base_model.py                # Abstract base class
│   ├── resnet_model.py              # ResNet18 / ResNet50
│   ├── efficientnet_model.py        # EfficientNet-B0 / B2
│   └── model_factory.py             # Factory: name → model instance
├── trainers/trainer.py              # Train loop, validation, checkpointing
├── utils/
│   ├── logger.py                    # Dual console + file logging
│   └── seed.py                      # Full reproducibility
├── scripts/
│   ├── train.sh                     # bash scripts/train.sh [model] [epochs]
│   ├── eval.sh                      # bash scripts/eval.sh  [checkpoint]
│   └── infer.sh                     # bash scripts/infer.sh <image>
├── outputs/
│   ├── logs/                        # Timestamped .log files
│   └── checkpoints/                 # best_model.pth
├── train.py                         # CLI entry point for training
├── evaluate.py                      # CLI entry point for evaluation
├── infer.py                         # CLI entry point for single-image inference
└── requirements.txt
```

## Key Design Decisions

| Area | Decision |
|---|---|
| **Model switching** | Factory pattern in [model_factory.py](file:///F:/Code/Basic_learning/Animal_project/models/model_factory.py) — add new architectures by registering one line |
| **Train/Val/Test split** | `random_split` with configurable ratios; separate augmentation pipelines via [_TransformWrapper](file:///F:/Code/Basic_learning/Animal_project/data/dataset_loader.py#169-193) |
| **Augmentation** | Training: flip, rotation, color jitter. Eval: resize + normalize only |
| **Checkpointing** | Saves `best_model.pth` by validation accuracy; optionally saves every epoch |
| **Logging** | Every run creates a timestamped log file + prints to console |
| **Reproducibility** | [set_seed()](file:///F:/Code/Basic_learning/Animal_project/utils/seed.py#14-32) locks Python, NumPy, PyTorch, and CuDNN |

## Usage

### Training
```bash
python train.py --config configs/config.yaml --model resnet18 --epochs 30
```

### Evaluation
```bash
python evaluate.py --config configs/config.yaml --checkpoint outputs/checkpoints/best_model.pth
```

### Single-image Inference
```bash
python infer.py --config configs/config.yaml --checkpoint outputs/checkpoints/best_model.pth --image path/to/photo.jpg
```

### Available models
`resnet18` · `resnet50` · `efficientnet_b0` · `efficientnet_b2`

## Verified

- ✅ All 18 project files created in the correct locations
- ✅ Output directories (`outputs/logs/`, `outputs/checkpoints/`) exist
- ✅ Shell scripts reference the correct Python entry points
