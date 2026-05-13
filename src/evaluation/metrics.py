from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support


@torch.no_grad()
def collect_predictions(model, dataloader, device: str):
    model.eval()
    y_true = []
    y_pred = []

    for inputs, labels in dataloader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        predictions = logits.argmax(dim=1).cpu().numpy()
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(predictions.tolist())

    return np.array(y_true), np.array(y_pred)


def summarize_metrics(y_true, y_pred, class_names: List[str]) -> Dict[str, object]:
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, target_names=class_names, zero_division=0),
    }
