"""Fine-tune the best above-water detector for smaller aerial subjects."""

from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "runs" / "drone_yolo11n" / "weights" / "best.pt"


def main() -> None:
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {WEIGHTS}")

    model = YOLO(str(WEIGHTS))
    model.train(
        data=str(ROOT / "drone_data.yaml"),
        epochs=30,
        imgsz=960,
        batch=2,
        device=0,
        workers=0,
        plots=False,
        project=str(ROOT / "runs"),
        name="drone_yolo11n_finetune_960",
        exist_ok=True,
        patience=10,
        lr0=0.0003,
        lrf=0.01,
        cos_lr=True,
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
