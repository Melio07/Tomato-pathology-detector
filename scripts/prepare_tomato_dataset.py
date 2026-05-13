from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
import sys

from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, RAW_TO_DISPLAY_CLASS_NAMES


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare a tomato leaf dataset from PlantVillage-style folders.")
    parser.add_argument("--source-dir", required=True, help="Path to the raw PlantVillage dataset root.")
    parser.add_argument("--output-dir", default=str(DATA_DIR / "processed" / "images"))
    parser.add_argument("--train-size", type=float, default=0.7)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def list_images(directory: Path):
    return sorted(
        [path for path in directory.glob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )


def copy_split(samples, destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    for source in samples:
        shutil.copy2(source, destination / source.name)


def main():
    args = parse_args()
    if round(args.train_size + args.val_size + args.test_size, 5) != 1.0:
        raise ValueError("train-size + val-size + test-size must equal 1.0")

    source_dir = Path(args.source_dir)
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    output_dir = Path(args.output_dir)
    splits_root = output_dir / "splits"

    summary = {"classes": {}, "source_dir": str(source_dir), "output_dir": str(output_dir)}

    for raw_name, display_name in RAW_TO_DISPLAY_CLASS_NAMES.items():
        class_source = source_dir / raw_name
        if not class_source.exists():
            continue

        images = list_images(class_source)
        if len(images) < 10:
            continue

        train_samples, temp_samples = train_test_split(
            images,
            train_size=args.train_size,
            random_state=args.seed,
            shuffle=True,
        )
        relative_val = args.val_size / (args.val_size + args.test_size)
        val_samples, test_samples = train_test_split(
            temp_samples,
            train_size=relative_val,
            random_state=args.seed,
            shuffle=True,
        )

        copy_split(train_samples, splits_root / "train" / display_name)
        copy_split(val_samples, splits_root / "val" / display_name)
        copy_split(test_samples, splits_root / "test" / display_name)

        summary["classes"][display_name] = {
            "train": len(train_samples),
            "val": len(val_samples),
            "test": len(test_samples),
            "total": len(images),
        }

    if not summary["classes"]:
        raise RuntimeError("No tomato classes were found. Check that your source folder uses PlantVillage class names.")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
