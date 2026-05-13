from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, IMAGE_SIZE, MODELS_DIR, OUTPUTS_DIR
from src.data.dataset import ImageClassificationDataset, build_transforms, load_split_samples
from src.evaluation.metrics import collect_predictions, summarize_metrics
from src.evaluation.plots import save_confusion_matrix, save_training_curves
from src.models.cnn_model import TomatoCNN
from src.training.trainer import fit


def parse_args():
    parser = argparse.ArgumentParser(description="Train a CNN baseline for tomato leaf disease classification.")
    parser.add_argument("--data-dir", default=str(DATA_DIR / "processed" / "images" / "splits"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--resume-checkpoint", default=None)
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataset(split_root: Path, split_name: str, image_size: int, train: bool):
    samples, class_names = load_split_samples(split_root / split_name)
    dataset = ImageClassificationDataset(samples, transform=build_transforms(image_size, train=train))
    return dataset, class_names


def main():
    args = parse_args()
    set_seed(args.seed)

    split_root = Path(args.data_dir)
    train_dir = split_root / "train"
    val_dir = split_root / "val"
    test_dir = split_root / "test"
    if not train_dir.exists() or not val_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(
            "Expected split dataset at data/processed/images/splits/{train,val,test}/<class_name>/*.jpg"
        )

    train_dataset, class_names = build_dataset(split_root, "train", IMAGE_SIZE, train=True)
    val_dataset, val_class_names = build_dataset(split_root, "val", IMAGE_SIZE, train=False)
    test_dataset, test_class_names = build_dataset(split_root, "test", IMAGE_SIZE, train=False)

    if class_names != val_class_names or class_names != test_class_names:
        raise RuntimeError("Class names differ between train/val/test splits.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_path = MODELS_DIR / "best_cnn.pt"
    model = TomatoCNN(num_classes=len(class_names), pretrained=True)
    if args.resume_checkpoint:
        resume_path = Path(args.resume_checkpoint)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        checkpoint = torch.load(resume_path, map_location="cpu")
        checkpoint_classes = checkpoint.get("class_names", [])
        if checkpoint_classes and checkpoint_classes != class_names:
            raise RuntimeError("Checkpoint class names do not match the current dataset splits.")
        model.load_state_dict(checkpoint["state_dict"])
        print(f"Loaded checkpoint for continued training: {resume_path}")

    model, history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        device=device,
        checkpoint_path=checkpoint_path,
        class_names=class_names,
        patience=args.patience,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()

    y_true, y_pred = collect_predictions(model, test_loader, device=device)
    metrics = summarize_metrics(y_true, y_pred, class_names)

    evaluation_dir = OUTPUTS_DIR / "baseline_evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    save_training_curves(history, evaluation_dir)
    save_confusion_matrix(metrics["confusion_matrix"], class_names, evaluation_dir)

    report = {
        "checkpoint": str(checkpoint_path),
        "device": device,
        "class_names": class_names,
        "history": history.__dict__,
        "metrics": metrics,
        "config": vars(args),
    }
    report_path = evaluation_dir / "metrics.json"
    report_path.write_text(json.dumps(report, indent=2))

    print(f"Saved trained checkpoint to: {checkpoint_path}")
    print(f"Saved evaluation report to: {report_path}")
    print(f"Test accuracy: {metrics['accuracy']:.4f}")
    print(f"Test precision: {metrics['precision']:.4f}")
    print(f"Test recall: {metrics['recall']:.4f}")
    print(f"Test F1-score: {metrics['f1_score']:.4f}")
    print(metrics["classification_report"])


if __name__ == "__main__":
    main()
