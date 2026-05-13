from pathlib import Path
from typing import List, Sequence

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class ImageClassificationDataset(Dataset):
    def __init__(self, samples: Sequence[tuple[str, int]], transform=None):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


class SequenceDataset(Dataset):
    def __init__(self, sequence_paths: Sequence[Sequence[str]], labels: Sequence[int], transform=None):
        self.sequence_paths = [list(paths) for paths in sequence_paths]
        self.labels = list(labels)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.sequence_paths)

    def __getitem__(self, index: int):
        frame_paths = self.sequence_paths[index]
        frames = []
        for frame_path in frame_paths:
            image = Image.open(frame_path).convert("RGB")
            if self.transform:
                image = self.transform(image)
            frames.append(image)
        stacked = torch.stack(frames)
        return stacked, self.labels[index]


def build_transforms(image_size: int, train: bool = False):
    if train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(p=0.15),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def scan_image_folder(root_dir: str | Path) -> tuple[List[tuple[str, int]], List[str]]:
    root = Path(root_dir)
    class_names = sorted([path.name for path in root.iterdir() if path.is_dir()])
    samples: list[tuple[str, int]] = []
    for label, class_name in enumerate(class_names):
        class_dir = root / class_name
        for image_path in class_dir.glob("*"):
            if image_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                samples.append((str(image_path), label))
    return samples, class_names


def load_split_samples(split_dir: str | Path) -> tuple[List[tuple[str, int]], List[str]]:
    return scan_image_folder(split_dir)


def scan_sequence_folder(root_dir: str | Path, min_frames: int = 2) -> tuple[List[List[str]], List[int], List[str]]:
    root = Path(root_dir)
    class_names = sorted([path.name for path in root.iterdir() if path.is_dir()])
    sequences: list[list[str]] = []
    labels: list[int] = []

    for label, class_name in enumerate(class_names):
        class_dir = root / class_name
        for sequence_dir in sorted([path for path in class_dir.iterdir() if path.is_dir()]):
            frame_paths = sorted(
                [
                    str(frame_path)
                    for frame_path in sequence_dir.glob("*")
                    if frame_path.suffix.lower() in {".jpg", ".jpeg", ".png"}
                ]
            )
            if len(frame_paths) >= min_frames:
                sequences.append(frame_paths)
                labels.append(label)

    return sequences, labels, class_names
