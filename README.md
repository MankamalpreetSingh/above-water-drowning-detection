# Above-Water Drowning Detection

This repository implements a YOLOv11-based computer vision system for
detecting drowning events in swimming pools from above-water imagery.

## Project Structure
- training/: model training scripts
- evaluation/: metrics and plots
- inference/: demo and ensemble inference
- data/: dataset configuration (no images stored)

## Models
- Baseline YOLOv11n
- Phase 2 robustness models (turbidity, glare, occlusion, color)
- Phase 3 combined model
- Ensemble inference

## Local drone workflow

This project uses only above-water data for its detector. The Roboflow export is not
committed to Git because it is large. Download the YOLOv11 archive, then extract its
`train`, `valid`, and `test` folders to `datasets/above_water/`.

Install dependencies:

```powershell
py -m pip install -r requirements.txt
```

Train the initial model:

```powershell
py training/train_drone.py
```

Use the resulting `runs/drone_yolo11n/weights/best.pt` with a local drone recording
or RTSP stream:

```powershell
py inference/drone_video.py --weights runs/drone_yolo11n/weights/best.pt --source drone.mp4
```

The current dataset has object-detection boxes, not body masks. Underwater body
segmentation may be useful later for a separate segmentation model, but it is not
mixed into this top-down training data.

