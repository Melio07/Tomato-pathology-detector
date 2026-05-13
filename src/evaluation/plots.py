from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import seaborn as sns


def save_training_curves(history, output_dir: str | Path):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.train_loss, label="Train Loss")
    plt.plot(history.val_loss, label="Val Loss")
    plt.title("Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.train_accuracy, label="Train Accuracy")
    plt.plot(history.val_accuracy, label="Val Accuracy")
    plt.title("Accuracy Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / "training_curves.png", dpi=180, bbox_inches="tight")
    plt.close()


def save_confusion_matrix(confusion_matrix, class_names: List[str], output_dir: str | Path):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(11, 8))
    sns.heatmap(confusion_matrix, annot=True, fmt="d", cmap="YlGn", xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close()
