#!/usr/bin/env python3
"""Build a balanced five-class YOLO dataset."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import uuid
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import urlretrieve

from PIL import Image
from tqdm import tqdm
import yaml


TARGET_CLASSES = ["person", "bottle", "chair", "laptop", "cell phone"]
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create 150 clean object crops per target class.")
    parser.add_argument("--output", default=Path("data/object5"), type=Path)
    parser.add_argument("--cache", default=Path("raw_dataset/coco_object_crops"), type=Path)
    parser.add_argument("--per-class", default=150, type=int)
    parser.add_argument("--img-size", default=640, type=int)
    parser.add_argument("--val-per-class", default=30, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--workers", default=12, type=int)
    return parser.parse_args()


def download_annotations(cache: Path) -> tuple[Path, Path]:
    cache.mkdir(parents=True, exist_ok=True)
    zip_path = cache / "annotations_trainval2017.zip"
    annotations_dir = cache / "annotations"

    if not zip_path.exists():
        print("Downloading COCO annotations...")
        urlretrieve(ANNOTATIONS_URL, zip_path)

    train_json = annotations_dir / "instances_train2017.json"
    val_json = annotations_dir / "instances_val2017.json"
    if not train_json.exists() or not val_json.exists():
        print("Extracting COCO annotations...")
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(cache)

    return train_json, val_json


def load_candidates(annotation_files: tuple[Path, Path]) -> dict[str, list[dict]]:
    candidates: dict[str, list[dict]] = defaultdict(list)

    for annotation_file in annotation_files:
        split = "train2017" if "train" in annotation_file.name else "val2017"
        with annotation_file.open("r", encoding="utf-8") as file:
            data = json.load(file)

        categories = {category["id"]: category["name"] for category in data["categories"]}
        target_category_ids = {
            category_id: name
            for category_id, name in categories.items()
            if name in TARGET_CLASSES
        }
        images = {image["id"]: image for image in data["images"]}

        for annotation in data["annotations"]:
            class_name = target_category_ids.get(annotation["category_id"])
            if not class_name or annotation.get("iscrowd", 0):
                continue
            x, y, width, height = annotation["bbox"]
            if width < 40 or height < 40:
                continue
            image = images[annotation["image_id"]]
            candidates[class_name].append(
                {
                    "split": split,
                    "file_name": image["file_name"],
                    "url": image["coco_url"],
                    "bbox": [x, y, width, height],
                    "area": annotation["area"],
                }
            )

    return candidates


def reset_output(output: Path) -> None:
    if output.exists():
        shutil.rmtree(output)
    for split in ("train", "val"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)


def download_image(candidate: dict, cache: Path) -> Path:
    image_dir = cache / "images" / candidate["split"]
    image_dir.mkdir(parents=True, exist_ok=True)
    image_path = image_dir / candidate["file_name"]
    if not image_path.exists():
        temp_path = image_path.with_suffix(f"{image_path.suffix}.{uuid.uuid4().hex}.part")
        urlretrieve(candidate["url"], temp_path)
        if not image_path.exists():
            temp_path.replace(image_path)
        else:
            temp_path.unlink(missing_ok=True)
    return image_path


def save_crop(
    candidate: dict,
    class_id: int,
    image_path: Path,
    output: Path,
    split: str,
    index: int,
    img_size: int,
) -> None:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        x, y, width, height = candidate["bbox"]
        left = max(0, int(round(x)))
        top = max(0, int(round(y)))
        right = min(image.width, int(round(x + width)))
        bottom = min(image.height, int(round(y + height)))
        crop = image.crop((left, top, right, bottom)).resize((img_size, img_size), Image.Resampling.LANCZOS)

    safe_name = TARGET_CLASSES[class_id].replace(" ", "_")
    stem = f"{class_id}_{safe_name}_{index:04d}"
    crop.save(output / "images" / split / f"{stem}.jpg", quality=92)
    (output / "labels" / split / f"{stem}.txt").write_text(
        f"{class_id} 0.5 0.5 1.0 1.0\n",
        encoding="utf-8",
    )


def build_one_crop(task: tuple[dict, int, Path, Path, str, int, int]) -> None:
    candidate, class_id, cache, output, split, index, img_size = task
    image_path = download_image(candidate, cache)
    save_crop(candidate, class_id, image_path, output, split, index, img_size)


def write_dataset_yaml(output: Path) -> None:
    config_path = Path("configs/object5.yaml")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "path": str(output.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {idx: name for idx, name in enumerate(TARGET_CLASSES)},
    }
    config_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    annotation_files = download_annotations(args.cache)
    candidates = load_candidates(annotation_files)
    reset_output(args.output)

    total_needed = args.per_class
    train_needed = args.per_class - args.val_per_class

    tasks: list[tuple[dict, int, Path, Path, str, int, int]] = []

    for class_id, class_name in enumerate(TARGET_CLASSES):
        class_candidates = sorted(candidates[class_name], key=lambda item: item["area"], reverse=True)
        random.shuffle(class_candidates)
        if len(class_candidates) < total_needed:
            raise RuntimeError(
                f"Only found {len(class_candidates)} usable '{class_name}' objects; need {total_needed}."
            )

        selected = class_candidates[:total_needed]
        for index, candidate in enumerate(selected):
            split = "train" if index < train_needed else "val"
            tasks.append((candidate, class_id, args.cache, args.output, split, index, args.img_size))

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(build_one_crop, task) for task in tasks]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Building object crops"):
            future.result()

    write_dataset_yaml(args.output)
    print(f"Created {args.per_class} cropped images per class in {args.output}")
    print(f"Train: {train_needed * len(TARGET_CLASSES)} images")
    print(f"Val: {args.val_per_class * len(TARGET_CLASSES)} images")


if __name__ == "__main__":
    main()
