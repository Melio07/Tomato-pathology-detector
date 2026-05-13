from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, IMAGE_SIZE, OUTPUTS_DIR
from src.data.dataset import ImageClassificationDataset, build_transforms, load_split_samples
from src.evaluation.metrics import collect_predictions, summarize_metrics
from src.evaluation.plots import save_confusion_matrix
from src.models.cnn_model import TomatoCNN


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained CNN baseline on the test split.")
    parser.add_argument("--data-dir", default=str(DATA_DIR / "processed" / "images" / "splits"))
    parser.add_argument("--checkpoint", default="models/best_cnn.pt")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    split_root = Path(args.data_dir)
    samples, class_names = load_split_samples(split_root / "test")
    if not samples:
        raise RuntimeError("No test samples were found.")

    dataset = ImageClassificationDataset(samples, transform=build_transforms(IMAGE_SIZE, train=False))
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    class_names = checkpoint["class_names"]
    model = TomatoCNN(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    y_true, y_pred = collect_predictions(model, dataloader, device=device)
    metrics = summarize_metrics(y_true, y_pred, class_names)

    evaluation_dir = OUTPUTS_DIR / "baseline_evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix(metrics["confusion_matrix"], class_names, evaluation_dir)
    report_path = evaluation_dir / "test_only_metrics.json"
    report_path.write_text(json.dumps(metrics, indent=2))

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
