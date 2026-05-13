from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader, random_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, MODELS_DIR, OUTPUTS_DIR, IMAGE_SIZE, SEQUENCE_LENGTH
from src.data.dataset import SequenceDataset, build_transforms, scan_sequence_folder
from src.evaluation.metrics import collect_predictions, summarize_metrics
from src.models.cnn_rnn_model import TomatoCNNGRU
from src.training.trainer import fit, save_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="Train a CNN + GRU model for tomato leaf pathology sequences.")
    parser.add_argument("--data-dir", type=str, default=str(DATA_DIR / "processed" / "sequences"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--checkpoint-name", type=str, default="best_cnn_rnn.pt")
    return parser.parse_args()


def normalize_sequence_length(sequence_paths: list[str], target_length: int) -> list[str]:
    if len(sequence_paths) >= target_length:
        return sequence_paths[:target_length]

    padded = list(sequence_paths)
    while len(padded) < target_length:
        padded.append(padded[-1])
    return padded


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(
            "Expected sequence dataset at data/processed/sequences/<class_name>/<sequence_id>/*.jpg"
        )

    sequence_paths, labels, class_names = scan_sequence_folder(data_dir, min_frames=2)
    if not sequence_paths:
        raise RuntimeError("No valid sequences were found. Add image sequences before training.")

    normalized_sequences = [normalize_sequence_length(paths, SEQUENCE_LENGTH) for paths in sequence_paths]
    transform = build_transforms(IMAGE_SIZE, train=True)
    dataset = SequenceDataset(normalized_sequences, labels, transform=transform)

    val_size = max(1, int(len(dataset) * args.val_split))
    train_size = len(dataset) - val_size
    if train_size <= 0:
        raise RuntimeError("Not enough sequence samples to split into training and validation sets.")

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TomatoCNNGRU(
        num_classes=len(class_names),
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        pretrained_backbone=True,
    )

    model, history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        device=device,
    )

    checkpoint_path = MODELS_DIR / args.checkpoint_name
    save_checkpoint(model, class_names, checkpoint_path)

    y_true, y_pred = collect_predictions(model.to(device), val_loader, device=device)
    metrics = summarize_metrics(y_true, y_pred, class_names)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    training_report = {
        "checkpoint": str(checkpoint_path),
        "device": device,
        "class_names": class_names,
        "history": history.__dict__,
        "metrics": metrics,
        "config": vars(args),
    }

    report_path = OUTPUTS_DIR / "cnn_gru_training_report.json"
    report_path.write_text(json.dumps(training_report, indent=2))

    print(f"Saved checkpoint to: {checkpoint_path}")
    print(f"Saved report to: {report_path}")
    print(f"Validation accuracy: {metrics['accuracy']:.4f}")
    print(f"Validation F1-score: {metrics['f1_score']:.4f}")


if __name__ == "__main__":
    main()
