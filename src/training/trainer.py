from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import torch
from torch import nn


@dataclass
class TrainingHistory:
    train_loss: List[float] = field(default_factory=list)
    train_accuracy: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    val_accuracy: List[float] = field(default_factory=list)
    learning_rates: List[float] = field(default_factory=list)


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    total_batches = len(dataloader)

    for batch_index, (inputs, labels) in enumerate(dataloader, start=1):
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        if batch_index == 1 or batch_index % 20 == 0 or batch_index == total_batches:
            running_loss = total_loss / max(total, 1)
            running_accuracy = correct / max(total, 1)
            print(
                f"    train batch {batch_index}/{total_batches} "
                f"loss={running_loss:.4f} acc={running_accuracy:.4f}"
            )

    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate_one_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    total_batches = len(dataloader)

    for batch_index, (inputs, labels) in enumerate(dataloader, start=1):
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        if batch_index == 1 or batch_index % 10 == 0 or batch_index == total_batches:
            running_loss = total_loss / max(total, 1)
            running_accuracy = correct / max(total, 1)
            print(
                f"    val batch {batch_index}/{total_batches} "
                f"loss={running_loss:.4f} acc={running_accuracy:.4f}"
            )

    return total_loss / max(total, 1), correct / max(total, 1)


def fit(
    model,
    train_loader,
    val_loader,
    epochs: int,
    learning_rate: float,
    device: str,
    checkpoint_path: str | Path | None = None,
    class_names: List[str] | None = None,
    patience: int = 5,
):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )
    history = TrainingHistory()
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs}")
        train_loss, train_accuracy = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_accuracy = evaluate_one_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history.train_loss.append(train_loss)
        history.train_accuracy.append(train_accuracy)
        history.val_loss.append(val_loss)
        history.val_accuracy.append(val_accuracy)
        history.learning_rates.append(optimizer.param_groups[0]["lr"])

        print(
            f"  train_loss={train_loss:.4f} "
            f"train_acc={train_accuracy:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_acc={val_accuracy:.4f} "
            f"lr={optimizer.param_groups[0]['lr']:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            if checkpoint_path:
                save_checkpoint(model, class_names or [], checkpoint_path)
                print(f"  saved checkpoint -> {checkpoint_path}")
        else:
            epochs_without_improvement += 1
            print(f"  no improvement ({epochs_without_improvement}/{patience})")
            if epochs_without_improvement >= patience:
                print("  early stopping triggered")
                break

    return model, history


def save_checkpoint(model, class_names: List[str], output_path: str | Path, extra: Dict | None = None):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": model.state_dict(), "class_names": class_names}
    if extra:
        payload.update(extra)
    torch.save(payload, output)
