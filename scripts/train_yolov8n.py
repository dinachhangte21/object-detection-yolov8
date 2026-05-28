#!/usr/bin/env python3
"""Train YOLOv8n on the five-class object dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8n for five object classes.")
    parser.add_argument("--data", default="configs/object5.yaml")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--epochs", default=50, type=int)
    parser.add_argument("--img-size", default=640, type=int)
    parser.add_argument("--batch", default=8, type=int)
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="object5_yolov8n")
    return parser.parse_args()


def best_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.img_size,
        batch=args.batch,
        device=best_device(),
        project=str(Path(args.project).resolve()),
        name=args.name,
        pretrained=True,
        plots=True,
        workers=4,
        patience=15,
    )


if __name__ == "__main__":
    main()
