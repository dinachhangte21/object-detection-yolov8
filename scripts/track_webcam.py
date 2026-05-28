#!/usr/bin/env python3
"""Realtime webcam object detection and tracking with YOLOv8n."""

from __future__ import annotations

import argparse
import time

import cv2
import torch
from ultralytics import YOLO


TARGET_CLASSES = ["person", "bottle", "chair", "laptop", "cell phone"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track five object classes from webcam.")
    parser.add_argument("--weights", default="runs/detect/object5_yolov8n/weights/best.pt")
    parser.add_argument("--camera", default=0, type=int)
    parser.add_argument("--img-size", default=640, type=int)
    parser.add_argument("--conf", default=0.35, type=float)
    parser.add_argument("--iou", default=0.5, type=float)
    parser.add_argument("--width", default=1280, type=int)
    parser.add_argument("--height", default=720, type=int)
    parser.add_argument("--tracker", default="bytetrack.yaml")
    return parser.parse_args()


def best_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def class_filter(model: YOLO) -> list[int]:
    model_names = [model.names[index] for index in sorted(model.names)]
    if model_names != TARGET_CLASSES:
        raise ValueError(
            "This project is configured to run only the custom five-class trained model. "
            f"Expected classes {TARGET_CLASSES}, but weights contain {model_names}."
        )
    return list(range(len(TARGET_CLASSES)))


def draw_fps(frame, fps: float) -> None:
    label = f"FPS: {fps:.1f}"
    cv2.rectangle(frame, (12, 12), (145, 48), (0, 0, 0), thickness=-1)
    cv2.putText(
        frame,
        label,
        (22, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)
    device = best_device()
    classes = class_filter(model)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    prev_time = time.perf_counter()
    smoothed_fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = model.track(
                frame,
                persist=True,
                tracker=args.tracker,
                imgsz=args.img_size,
                conf=args.conf,
                iou=args.iou,
                classes=classes,
                device=device,
                verbose=False,
            )

            annotated = results[0].plot()
            now = time.perf_counter()
            instant_fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            smoothed_fps = instant_fps if smoothed_fps == 0 else (0.9 * smoothed_fps + 0.1 * instant_fps)
            draw_fps(annotated, smoothed_fps)

            cv2.imshow("YOLOv8n Object Tracking - press q to quit", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
