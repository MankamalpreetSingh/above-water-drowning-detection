"""Run a trained YOLO model over a drone video, webcam, or RTSP source."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Video path, camera index, or RTSP URL.")
    parser.add_argument("--confidence", type=float, default=0.45)
    parser.add_argument("--persist-frames", type=int, default=15)
    return parser.parse_args()


def open_source(source: str) -> cv2.VideoCapture:
    return cv2.VideoCapture(int(source) if source.isdigit() else source)


def main() -> None:
    args = parse_args()
    model = YOLO(str(args.weights))
    capture = open_source(args.source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source: {args.source}")

    danger_frames = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break

        result = model(frame, conf=args.confidence, verbose=False)[0]
        drowning = any(model.names[int(box.cls)] == "drowning" for box in result.boxes)
        danger_frames = danger_frames + 1 if drowning else 0
        annotated = result.plot()
        if danger_frames >= args.persist_frames:
            cv2.putText(annotated, "CHECK SWIMMER", (20, 45), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (0, 0, 255), 3, cv2.LINE_AA)
        cv2.imshow("Drone drowning detection (press q to quit)", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
