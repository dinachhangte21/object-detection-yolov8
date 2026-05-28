# Five-Class Real-time Object Detection and Tracking

This project trains and runs a custom YOLOv8n detector for exactly five classes:

- person
- bottle
- chair
- laptop
- cell phone


## Project Structure

```text
.
├── configs/
│   └── object5.yaml
├── data/
│   └── object5/
│       ├── images/
│       │   ├── train/
│       │   └── val/
│       └── labels/
│           ├── train/
│           └── val/
├── scripts/
│   ├── build_coco_object_crops.py
│   ├── train_yolov8n.py
│   └── track_webcam.py
├── requirements.txt
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

```text
data/object5/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

Each label file must contain YOLO bounding boxes:

```text
class_id x_center y_center width height
```

All coordinates are normalized from `0` to `1`.

Dataset size:

- train: 120 images per class, 600 images total
- val: 30 images per class, 150 images total
- total: 750 images and 750 YOLO label files

The dataset was created as clean single-object crops from COCO objects. To recreate it:

```bash
python scripts/build_coco_object_crops.py \
  --output data/object5 \
  --per-class 150 \
  --val-per-class 30 \
  --img-size 640
```

This creates 120 training images and 30 validation images per class. Each image is cropped around one target object and each YOLO label contains only one of the five required class ids.

## Image Preprocessing

The crop builder resizes every object image to `640x640`. During YOLO training, Ultralytics handles normalization, color conversion, augmentation, and feature learning automatically.

## Train YOLOv8n

```bash
python scripts/train_yolov8n.py \
  --data configs/object5.yaml \
  --epochs 50 \
  --img-size 640 \
  --batch 8
```

The trained weights will be saved under:

```text
runs/detect/object5_yolov8n/weights/best.pt
```

## Real-time Tracking

Run tracking from webcam:

```bash
python scripts/track_webcam.py \
  --img-size 640 \
  --conf 0.35
```

The display includes:

- bounding boxes
- track ids
- class names
- confidence scores
- live FPS

Press `q` to quit.

## FPS Optimization

For best webcam performance on a MacBook:

- use the fine-tuned YOLOv8n weights in `runs/detect/object5_yolov8n/weights/best.pt`
- use `--img-size 416` or `--img-size 512` for higher FPS
- increase `--conf` to reduce low-confidence boxes
- keep class filtering enabled for only the five target classes
- use MPS automatically on Apple Silicon
- close heavy background apps while running webcam inference

Example faster run:

```bash
python scripts/track_webcam.py --img-size 416 --conf 0.45
```
