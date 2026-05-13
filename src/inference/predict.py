from collections import deque
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from PIL import Image
import torch

from src.config import DEFAULT_CLASSES, IMAGE_SIZE, SEQUENCE_LENGTH
from src.data.dataset import build_transforms
from src.models.cnn_model import TomatoCNN
from src.models.cnn_rnn_model import TomatoCNNGRU


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_cnn_model(checkpoint_path: str | Path | None = None, class_names: Sequence[str] | None = None):
    labels = list(class_names or DEFAULT_CLASSES)
    model = TomatoCNN(num_classes=len(labels), pretrained=False)
    if checkpoint_path and Path(checkpoint_path).exists():
        payload = torch.load(checkpoint_path, map_location=DEVICE)
        model.load_state_dict(payload["state_dict"])
        labels = payload.get("class_names", labels)
    model.to(DEVICE).eval()
    return model, labels


def load_cnn_rnn_model(checkpoint_path: str | Path | None = None, class_names: Sequence[str] | None = None):
    labels = list(class_names or DEFAULT_CLASSES)
    model = TomatoCNNGRU(num_classes=len(labels), pretrained_backbone=False)
    if checkpoint_path and Path(checkpoint_path).exists():
        payload = torch.load(checkpoint_path, map_location=DEVICE)
        model.load_state_dict(payload["state_dict"])
        labels = payload.get("class_names", labels)
    model.to(DEVICE).eval()
    return model, labels


def _to_tensor(image: Image.Image):
    transform = build_transforms(IMAGE_SIZE, train=False)
    return transform(image).unsqueeze(0).to(DEVICE)


@torch.no_grad()
def predict_image(model, image: Image.Image, class_names: Sequence[str]):
    tensor = _to_tensor(image)
    output = model(tensor)
    logits = output.logits if hasattr(output, "logits") else output
    probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
    index = int(np.argmax(probabilities))
    return {
        "label": class_names[index],
        "confidence": float(probabilities[index]),
        "probabilities": dict(zip(class_names, probabilities.tolist())),
    }


def _frame_to_tensor(frame: np.ndarray):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    transform = build_transforms(IMAGE_SIZE, train=False)
    return transform(image)


@torch.no_grad()
def predict_video_sequence(model, frames: Iterable[np.ndarray], class_names: Sequence[str]):
    sequence = [_frame_to_tensor(frame) for frame in frames]
    if not sequence:
        raise ValueError("At least one frame is required for sequence prediction.")
    while len(sequence) < SEQUENCE_LENGTH:
        sequence.append(sequence[-1].clone())
    sequence = sequence[:SEQUENCE_LENGTH]
    tensor = torch.stack(sequence).unsqueeze(0).to(DEVICE)
    logits = model(tensor)
    probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
    index = int(np.argmax(probabilities))
    return {
        "label": class_names[index],
        "confidence": float(probabilities[index]),
        "probabilities": dict(zip(class_names, probabilities.tolist())),
    }


def sample_video_frames(video_path: str | Path, max_frames: int = SEQUENCE_LENGTH):
    capture = cv2.VideoCapture(str(video_path))
    frames = []
    while capture.isOpened() and len(frames) < max_frames:
        success, frame = capture.read()
        if not success:
            break
        frames.append(frame)
    capture.release()
    return frames
