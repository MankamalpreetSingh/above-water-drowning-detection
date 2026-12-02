"""Train a small YOLO model for top-down pool or drone footage."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "drone_data.yaml")
    parser.add_argument("--model", default="yolo11n.pt", help="Start with the small model.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None, help="Use 0 for an NVIDIA GPU; omit for auto.")
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Keep 0 on Windows; multiprocessing workers can exit unexpectedly.",
    )
    parser.add_argument("--fraction", type=float, default=1.0, help="Dataset fraction for a smoke test.")
    return parser.parse_args()


def dataset_root(data_file: Path) -> Path:
    config = yaml.safe_load(data_file.read_text(encoding="utf-8"))
    return (data_file.parent / config["path"]).resolve()


def validate_dataset(data_file: Path) -> None:
    root = dataset_root(data_file)
    missing = [
        split
        for split in ("train", "valid")
        if not (root / split / "images").is_dir() or not (root / split / "labels").is_dir()
    ]
    if missing:
        raise FileNotFoundError(
            f"Dataset is not ready at {root}. Missing YOLO folders for: {', '.join(missing)}. "
            "Extract the Roboflow YOLOv11 download into datasets/above_water first."
        )


def main() -> None:
    args = parse_args()
    data_file = args.data.resolve()
    validate_dataset(data_file)

    model = YOLO(args.model)
    model.train(
        data=str(data_file),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        fraction=args.fraction,
        # Avoid an OpenCV plotting-thread crash on the local Windows/Python build.
        plots=False,
        project=str(ROOT / "runs"),
        name="drone_yolo11n",
        exist_ok=True,
        patience=20,
        # Mild augmentations help with variations in camera angle and sunlight.
        degrees=8.0,
        translate=0.08,
        scale=0.35,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.35,
    )


if __name__ == "__main__":
    main()
