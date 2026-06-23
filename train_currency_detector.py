import argparse
import hashlib
import os
import random
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps
from ultralytics import YOLO


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PROJECT_ROOT = Path(__file__).resolve().parent


def amount_from_label(label: str) -> Optional[int]:
    match = re.search(r"\d+", label)
    if not match:
        return None
    return int(match.group(0))


def iter_images(root: Path) -> list[Path]:
    if root.is_file() and root.suffix.lower() in IMAGE_EXTENSIONS:
        return [root]
    if not root.is_dir():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        try:
            destination.symlink_to(source)
        except OSError:
            shutil.copy2(source, destination)


def normalized_split(split: str) -> str:
    if split == "valid":
        return "val"
    return split


def split_for_path(path: Path, train_ratio: float, val_ratio: float, seed: int) -> str:
    digest = hashlib.sha1(f"{path}-{seed}".encode()).hexdigest()
    value = int(digest[:8], 16) / 0xFFFFFFFF
    if value < train_ratio:
        return "train"
    if value < train_ratio + val_ratio:
        return "val"
    return "test"


def image_size(image_path: Path) -> tuple[int, int]:
    image = ImageOps.exif_transpose(Image.open(image_path))
    return image.size


def destination_stem(prefix: str, source_path: Path) -> str:
    digest = hashlib.sha1(str(source_path.resolve()).encode()).hexdigest()[:12]
    clean_prefix = re.sub(r"[^a-zA-Z0-9]+", "_", prefix).strip("_").lower()
    return f"{clean_prefix}-{source_path.stem}-{digest}"


def add_sample(
    source_image: Path,
    prepared_root: Path,
    split: str,
    prefix: str,
    boxes: list[tuple[int, float, float, float, float]],
) -> Counter:
    split = normalized_split(split)
    stem = destination_stem(prefix, source_image)
    image_destination = prepared_root / "images" / split / f"{stem}{source_image.suffix.lower()}"
    label_destination = prepared_root / "labels" / split / f"{stem}.txt"

    link_or_copy(source_image, image_destination)
    label_destination.parent.mkdir(parents=True, exist_ok=True)
    label_destination.write_text(
        "".join(
            f"{class_id} {xc:.6f} {yc:.6f} {width:.6f} {height:.6f}\n"
            for class_id, xc, yc, width, height in boxes
        )
    )

    counts = Counter({f"{split}:images": 1})
    if boxes:
        for class_id, *_ in boxes:
            counts[f"{split}:class:{class_id}"] += 1
    else:
        counts[f"{split}:empty"] += 1
    return counts


def full_image_box(image_path: Path, class_id: int) -> list[tuple[int, float, float, float, float]]:
    image_size(image_path)
    return [(class_id, 0.5, 0.5, 1.0, 1.0)]


def voc_box_to_yolo(
    class_id: int,
    width: int,
    height: int,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
) -> Optional[tuple[int, float, float, float, float]]:
    xmin = max(0.0, min(float(width), xmin))
    xmax = max(0.0, min(float(width), xmax))
    ymin = max(0.0, min(float(height), ymin))
    ymax = max(0.0, min(float(height), ymax))
    box_width = xmax - xmin
    box_height = ymax - ymin
    if box_width <= 2 or box_height <= 2 or width <= 0 or height <= 0:
        return None
    xc = (xmin + xmax) / 2.0 / width
    yc = (ymin + ymax) / 2.0 / height
    return (
        class_id,
        xc,
        yc,
        box_width / width,
        box_height / height,
    )


def parse_voc_boxes(xml_path: Path, class_to_id: dict[int, int]) -> list[tuple[int, float, float, float, float]]:
    root = ET.parse(xml_path).getroot()
    width = int(float(root.findtext("./size/width") or 0))
    height = int(float(root.findtext("./size/height") or 0))
    boxes: list[tuple[int, float, float, float, float]] = []

    for obj in root.findall(".//object"):
        amount = amount_from_label(obj.findtext("name") or "")
        if amount not in class_to_id:
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        yolo_box = voc_box_to_yolo(
            class_id=class_to_id[amount],
            width=width,
            height=height,
            xmin=float(box.findtext("xmin") or 0),
            ymin=float(box.findtext("ymin") or 0),
            xmax=float(box.findtext("xmax") or 0),
            ymax=float(box.findtext("ymax") or 0),
        )
        if yolo_box is not None:
            boxes.append(yolo_box)
    return boxes


def add_classification_dataset(
    source_root: Path,
    prepared_root: Path,
    class_to_id: dict[int, int],
) -> Counter:
    counts = Counter()
    split_map = {"train": "train", "valid": "val", "val": "val", "test": "test"}

    for source_split, prepared_split in split_map.items():
        split_root = source_root / source_split
        if not split_root.exists():
            continue

        for class_root in sorted(path for path in split_root.iterdir() if path.is_dir()):
            amount = amount_from_label(class_root.name)
            for image_path in iter_images(class_root):
                if amount in class_to_id:
                    boxes = full_image_box(image_path, class_to_id[amount])
                else:
                    boxes = []
                counts.update(
                    add_sample(
                        source_image=image_path,
                        prepared_root=prepared_root,
                        split=prepared_split,
                        prefix=f"classification_{class_root.name}",
                        boxes=boxes,
                    )
                )
    return counts


def add_voc_dataset(
    source_roots: list[Path],
    prepared_root: Path,
    class_to_id: dict[int, int],
    train_ratio: float,
    val_ratio: float,
    seed: int,
    max_images: Optional[int],
) -> Counter:
    counts = Counter()
    xml_paths: list[Path] = []
    for source_root in source_roots:
        xml_paths.extend(sorted(source_root.rglob("*.xml")))

    if max_images is not None:
        rng = random.Random(seed)
        rng.shuffle(xml_paths)
        xml_paths = xml_paths[:max_images]

    for xml_path in xml_paths:
        image_path = xml_path.with_suffix(".jpg")
        if not image_path.exists():
            for suffix in IMAGE_EXTENSIONS:
                candidate = xml_path.with_suffix(suffix)
                if candidate.exists():
                    image_path = candidate
                    break
        if not image_path.exists():
            counts["skipped:missing_image"] += 1
            continue

        try:
            boxes = parse_voc_boxes(xml_path, class_to_id=class_to_id)
        except Exception as exc:
            counts[f"skipped:bad_xml:{type(exc).__name__}"] += 1
            continue

        split = split_for_path(
            image_path,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )
        counts.update(
            add_sample(
                source_image=image_path,
                prepared_root=prepared_root,
                split=split,
                prefix=f"voc_{xml_path.parent.name}",
                boxes=boxes,
            )
        )
    return counts


def add_hard_cases(
    source_roots: list[Path],
    prepared_root: Path,
    class_to_id: dict[int, int],
) -> Counter:
    counts = Counter()
    for source_root in source_roots:
        if not source_root.exists():
            continue
        for class_root in sorted(path for path in source_root.iterdir() if path.is_dir()):
            amount = amount_from_label(class_root.name)
            if amount not in class_to_id:
                continue
            for image_path in iter_images(class_root):
                counts.update(
                    add_sample(
                        source_image=image_path,
                        prepared_root=prepared_root,
                        split="train",
                        prefix=f"hardcase_{class_root.name}",
                        boxes=full_image_box(image_path, class_to_id[amount]),
                    )
                )
    return counts


def add_negative_sources(
    source_roots: list[Path],
    prepared_root: Path,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Counter:
    counts = Counter()
    for source_root in source_roots:
        for image_path in iter_images(source_root):
            split = split_for_path(
                image_path,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                seed=seed,
            )
            counts.update(
                add_sample(
                    source_image=image_path,
                    prepared_root=prepared_root,
                    split=split,
                    prefix="negative",
                    boxes=[],
                )
            )
    return counts


def write_data_yaml(prepared_root: Path, class_names: list[str]) -> Path:
    yaml_path = prepared_root / "currency_detector.yaml"
    quoted_root = str(prepared_root).replace("'", "''")
    lines = [
        f"path: '{quoted_root}'",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    for index, name in enumerate(class_names):
        lines.append(f"  {index}: '{name}'")
    yaml_path.write_text("\n".join(lines) + "\n")
    return yaml_path


def prepare_detection_dataset(args: argparse.Namespace, class_names: list[str]) -> Path:
    prepared_root = (
        args.prepared_data if args.prepared_data.is_absolute() else PROJECT_ROOT / args.prepared_data
    )
    if prepared_root.exists():
        shutil.rmtree(prepared_root)

    class_to_id = {int(name): index for index, name in enumerate(class_names)}
    counts = Counter()

    if args.classification_data is not None:
        classification_root = (
            args.classification_data
            if args.classification_data.is_absolute()
            else PROJECT_ROOT / args.classification_data
        )
        counts.update(
            add_classification_dataset(
                source_root=classification_root,
                prepared_root=prepared_root,
                class_to_id=class_to_id,
            )
        )

    voc_roots = [
        source if source.is_absolute() else PROJECT_ROOT / source
        for source in (args.voc_data or [])
    ]
    counts.update(
        add_voc_dataset(
            source_roots=voc_roots,
            prepared_root=prepared_root,
            class_to_id=class_to_id,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
            max_images=args.max_voc_images,
        )
    )

    hard_case_roots = [
        source if source.is_absolute() else PROJECT_ROOT / source
        for source in (args.hard_case_source or [])
    ]
    counts.update(
        add_hard_cases(
            source_roots=hard_case_roots,
            prepared_root=prepared_root,
            class_to_id=class_to_id,
        )
    )

    negative_roots = [
        source if source.is_absolute() else PROJECT_ROOT / source
        for source in (args.negative_source or [])
    ]
    counts.update(
        add_negative_sources(
            source_roots=negative_roots,
            prepared_root=prepared_root,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
    )

    yaml_path = write_data_yaml(prepared_root, class_names=class_names)
    print(f"Prepared detector dataset: {prepared_root}")
    print(f"Data YAML: {yaml_path}")
    for split in ("train", "val", "test"):
        print(f"{split} images: {counts[f'{split}:images']}")
        print(f"{split} empty images: {counts[f'{split}:empty']}")
        for index, name in enumerate(class_names):
            print(f"  {name}: {counts[f'{split}:class:{index}']}")
    for key, count in sorted(counts.items()):
        if key.startswith("skipped:"):
            print(f"{key}: {count}")
    return yaml_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO detector for Egyptian banknotes")
    parser.add_argument(
        "--classification-data",
        type=Path,
        default=Path("dataset"),
        help="Old classification dataset root with train/valid/test folders.",
    )
    parser.add_argument(
        "--voc-data",
        action="append",
        type=Path,
        default=[Path("dataset/ahmed_raafat_dataset")],
        help="Pascal VOC XML dataset root. Repeatable.",
    )
    parser.add_argument(
        "--hard-case-source",
        action="append",
        type=Path,
        default=[Path("assets/hard_cases")],
        help="Extra real camera positives in folders named by denomination.",
    )
    parser.add_argument(
        "--negative-source",
        action="append",
        type=Path,
        default=[Path("assets/negative_sources")],
        help="No-banknote images; labels are written empty.",
    )
    parser.add_argument(
        "--prepared-data",
        type=Path,
        default=Path("prepared_datasets/currency_detector_combined"),
        help="Generated YOLO detection dataset.",
    )
    parser.add_argument(
        "--classes",
        type=str,
        default="1,5,10,20,50,100,200",
        help="Comma-separated denomination classes.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.82)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-voc-images",
        type=int,
        default=None,
        help="Optional debug limit for VOC images.",
    )
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--freeze", type=int, default=None)
    parser.add_argument(
        "--fraction",
        type=float,
        default=1.0,
        help="Fraction of the training dataset to use; keep 1.0 for final training.",
    )
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--project", type=Path, default=Path("runs/detect"))
    parser.add_argument("--name", type=str, default="currency-detector-combined-n416")
    parser.add_argument("--export-onnx", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    class_names = [name.strip() for name in args.classes.split(",") if name.strip()]
    if not class_names:
        raise ValueError("At least one class is required.")

    prepared_root = (
        args.prepared_data if args.prepared_data.is_absolute() else PROJECT_ROOT / args.prepared_data
    )
    yaml_path = prepared_root / "currency_detector.yaml"
    if not args.skip_prepare:
        yaml_path = prepare_detection_dataset(args, class_names=class_names)
    elif not yaml_path.exists():
        raise FileNotFoundError(f"Prepared YAML not found: {yaml_path}")

    if args.prepare_only:
        return

    model = YOLO(args.model)
    project_root = args.project if args.project.is_absolute() else PROJECT_ROOT / args.project
    train_kwargs = {
        "data": str(yaml_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "workers": args.workers,
        "fraction": args.fraction,
        "project": str(project_root),
        "name": args.name,
        "exist_ok": True,
        "cache": args.cache,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "weight_decay": 0.0005,
        "cos_lr": True,
        "degrees": 12,
        "translate": 0.08,
        "scale": 0.35,
        "shear": 2,
        "perspective": 0.0008,
        "fliplr": 0.0,
        "hsv_h": 0.015,
        "hsv_s": 0.25,
        "hsv_v": 0.2,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device
    if args.freeze is not None:
        train_kwargs["freeze"] = args.freeze

    results = model.train(**train_kwargs)
    best_model_path = Path(results.save_dir) / "weights" / "best.pt"

    best_model = YOLO(str(best_model_path))
    best_model.val(
        data=str(yaml_path),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(project_root),
        name=f"{args.name}-test",
        exist_ok=True,
    )

    if args.export_onnx:
        best_model.export(format="onnx", imgsz=args.imgsz, simplify=True)

    print(f"Training complete. Best weights: {best_model_path}")


if __name__ == "__main__":
    main()
