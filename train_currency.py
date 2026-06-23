import argparse
import hashlib
import os
import random
import re
import shutil
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps
from ultralytics import YOLO


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PROJECT_ROOT = Path(__file__).resolve().parent


def normalize_class_name(name: str, keep_variants: bool) -> str:
    if keep_variants:
        return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()

    match = re.search(r"\d+", name)
    if not match:
        return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
    return match.group(0)


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        try:
            destination.symlink_to(source)
        except OSError:
            shutil.copy2(source, destination)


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


def write_negative_samples(
    negative_sources: list[Path],
    prepared_root: Path,
    class_name: str,
    samples_per_image: int,
    seed: int,
    output_size: int,
) -> dict[str, int]:
    if samples_per_image <= 0:
        return {}

    rng = random.Random(seed)
    source_images: list[Path] = []
    for source in negative_sources:
        source_images.extend(iter_images(source))

    counts = {"train": 0, "val": 0, "test": 0}
    split_sequence = ("train", "train", "train", "train", "val", "test")

    for source_image in source_images:
        try:
            image = ImageOps.exif_transpose(Image.open(source_image)).convert("RGB")
        except Exception as exc:
            print(f"Skipping negative source {source_image}: {exc}")
            continue

        width, height = image.size
        if width < 64 or height < 64:
            continue

        for sample_index in range(samples_per_image):
            split = split_sequence[sample_index % len(split_sequence)]
            crop_size = rng.randint(
                max(64, min(width, height) // 6),
                max(65, min(width, height) // 2),
            )
            left = rng.randint(0, max(0, width - crop_size))
            top = rng.randint(0, max(0, height - crop_size))
            crop = image.crop((left, top, left + crop_size, top + crop_size))

            if rng.random() < 0.5:
                crop = ImageOps.mirror(crop)
            if rng.random() < 0.35:
                crop = crop.rotate(rng.uniform(-8, 8), resample=Image.Resampling.BICUBIC)
            crop = ImageEnhance.Brightness(crop).enhance(rng.uniform(0.75, 1.25))
            crop = ImageEnhance.Contrast(crop).enhance(rng.uniform(0.8, 1.25))
            crop = crop.resize((output_size, output_size), Image.Resampling.LANCZOS)

            digest = hashlib.sha1(
                f"{source_image}-{sample_index}-{left}-{top}".encode()
            ).hexdigest()[:10]
            destination = prepared_root / split / class_name / f"negative-{digest}.jpg"
            destination.parent.mkdir(parents=True, exist_ok=True)
            crop.save(destination, quality=92)
            counts[split] += 1

    return counts


def partial_crop(image: Image.Image, rng: random.Random) -> Image.Image:
    width, height = image.size
    keep_ratio = rng.uniform(0.48, 0.68)
    mode = rng.choice(("left", "right", "top", "bottom", "center_w", "center_h"))

    if mode in {"left", "right", "center_w"}:
        crop_width = max(64, int(width * keep_ratio))
        if mode == "left":
            left = 0
        elif mode == "right":
            left = width - crop_width
        else:
            left = rng.randint(0, max(0, width - crop_width))
        return image.crop((left, 0, left + crop_width, height))

    crop_height = max(64, int(height * keep_ratio))
    if mode == "top":
        top = 0
    elif mode == "bottom":
        top = height - crop_height
    else:
        top = rng.randint(0, max(0, height - crop_height))
    return image.crop((0, top, width, top + crop_height))


def augment_partial_positive(crop: Image.Image, rng: random.Random, output_size: int) -> Image.Image:
    if rng.random() < 0.35:
        crop = crop.rotate(
            rng.uniform(-6, 6),
            resample=Image.Resampling.BICUBIC,
            expand=False,
        )
    crop = ImageEnhance.Brightness(crop).enhance(rng.uniform(0.82, 1.18))
    crop = ImageEnhance.Contrast(crop).enhance(rng.uniform(0.86, 1.18))
    crop = ImageEnhance.Color(crop).enhance(rng.uniform(0.9, 1.12))
    return crop.resize((output_size, output_size), Image.Resampling.LANCZOS)


def write_partial_positive_samples(
    source_root: Path,
    prepared_root: Path,
    keep_variants: bool,
    samples_per_image: int,
    seed: int,
    output_size: int,
) -> dict[str, dict[str, int]]:
    if samples_per_image <= 0:
        return {}

    rng = random.Random(seed + 1009)
    split_map = {"train": "train", "valid": "val", "val": "val", "test": "test"}
    counts: dict[str, dict[str, int]] = {}

    for source_split, prepared_split in split_map.items():
        split_root = source_root / source_split
        if not split_root.exists():
            continue

        for class_root in sorted(path for path in split_root.iterdir() if path.is_dir()):
            class_name = normalize_class_name(class_root.name, keep_variants=keep_variants)
            target_class_root = prepared_root / prepared_split / class_name

            for image_path in sorted(class_root.rglob("*")):
                if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                try:
                    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
                except Exception as exc:
                    print(f"Skipping partial source {image_path}: {exc}")
                    continue

                width, height = image.size
                if width < 96 or height < 96:
                    continue

                for sample_index in range(samples_per_image):
                    crop = partial_crop(image, rng)
                    crop = augment_partial_positive(crop, rng, output_size=output_size)
                    digest = hashlib.sha1(
                        f"{image_path.relative_to(source_root)}-{sample_index}-{seed}".encode()
                    ).hexdigest()[:10]
                    destination = target_class_root / f"{image_path.stem}-partial-{digest}.jpg"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    crop.save(destination, quality=92)
                    counts.setdefault(prepared_split, {}).setdefault(class_name, 0)
                    counts[prepared_split][class_name] += 1

    return counts


def write_hard_case_positive_samples(
    hard_case_sources: list[Path],
    prepared_root: Path,
    keep_variants: bool,
) -> dict[str, int]:
    counts: dict[str, int] = {}

    for source_root in hard_case_sources:
        if not source_root.exists() or not source_root.is_dir():
            continue

        class_groups: list[tuple[Path, list[Path]]] = [
            (path, iter_images(path))
            for path in sorted(source_root.iterdir())
            if path.is_dir()
        ]
        direct_images = [
            path
            for path in sorted(source_root.iterdir())
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if direct_images:
            class_groups.append((source_root, direct_images))

        for class_root, image_paths in class_groups:
            class_name = normalize_class_name(class_root.name, keep_variants=keep_variants)
            if not class_name:
                continue

            for image_path in image_paths:
                digest = hashlib.sha1(str(image_path.resolve()).encode()).hexdigest()[:10]
                target_name = f"{image_path.stem}-hard-{digest}{image_path.suffix.lower()}"
                destination = prepared_root / "train" / class_name / target_name
                link_or_copy(image_path, destination)
                counts.setdefault(class_name, 0)
                counts[class_name] += 1

    return counts


def prepare_dataset(
    source_root: Path,
    prepared_root: Path,
    keep_variants: bool,
    balance_train: bool,
    negative_sources: list[Path],
    hard_case_sources: list[Path],
    negative_class_name: str,
    negative_samples_per_image: int,
    partial_positive_samples_per_image: int,
    seed: int,
    image_size: int,
) -> None:
    if prepared_root.resolve() == source_root.resolve():
        raise ValueError("Prepared dataset path must be different from the source dataset path.")

    if prepared_root.exists():
        shutil.rmtree(prepared_root)

    split_map = {"train": "train", "valid": "val", "val": "val", "test": "test"}
    counts: dict[str, dict[str, int]] = {}

    for source_split, prepared_split in split_map.items():
        split_root = source_root / source_split
        if not split_root.exists():
            continue

        for class_root in sorted(path for path in split_root.iterdir() if path.is_dir()):
            class_name = normalize_class_name(class_root.name, keep_variants=keep_variants)
            target_class_root = prepared_root / prepared_split / class_name

            for image_path in sorted(class_root.rglob("*")):
                if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                digest = hashlib.sha1(str(image_path.relative_to(source_root)).encode()).hexdigest()[:10]
                target_name = f"{image_path.stem}-{digest}{image_path.suffix.lower()}"
                link_or_copy(image_path, target_class_root / target_name)
                counts.setdefault(prepared_split, {}).setdefault(class_name, 0)
                counts[prepared_split][class_name] += 1

    partial_counts = write_partial_positive_samples(
        source_root=source_root,
        prepared_root=prepared_root,
        keep_variants=keep_variants,
        samples_per_image=partial_positive_samples_per_image,
        seed=seed,
        output_size=image_size,
    )
    for split, class_counts in partial_counts.items():
        for class_name, count in class_counts.items():
            counts.setdefault(split, {}).setdefault(class_name, 0)
            counts[split][class_name] += count

    hard_case_counts = write_hard_case_positive_samples(
        hard_case_sources=hard_case_sources,
        prepared_root=prepared_root,
        keep_variants=keep_variants,
    )
    for class_name, count in hard_case_counts.items():
        counts.setdefault("train", {}).setdefault(class_name, 0)
        counts["train"][class_name] += count

    negative_counts = write_negative_samples(
        negative_sources=negative_sources,
        prepared_root=prepared_root,
        class_name=negative_class_name,
        samples_per_image=negative_samples_per_image,
        seed=seed,
        output_size=image_size,
    )
    for split, count in negative_counts.items():
        if count:
            counts.setdefault(split, {})[negative_class_name] = count

    if balance_train and "train" in counts:
        train_counts = counts["train"]
        target_count = max(train_counts.values())
        for class_name, count in sorted(train_counts.items()):
            if count >= target_count:
                continue
            class_root = prepared_root / "train" / class_name
            images = sorted(
                image_path
                for image_path in class_root.iterdir()
                if image_path.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not images:
                continue
            needed = target_count - count
            for index in range(needed):
                source = images[index % len(images)]
                destination = class_root / f"{source.stem}-repeat-{index:04d}{source.suffix}"
                link_or_copy(source, destination)
            counts["train"][class_name] = target_count

    if "train" not in counts or "val" not in counts:
        raise FileNotFoundError(
            f"Expected train and valid/val folders inside {source_root}, but could not prepare both."
        )

    print(f"Prepared dataset: {prepared_root}")
    for split in ("train", "val", "test"):
        if split not in counts:
            continue
        print(f"{split}:")
        for class_name, count in sorted(
            counts[split].items(),
            key=lambda item: (0, int(item[0])) if item[0].isdigit() else (1, item[0]),
        ):
            print(f"  {class_name}: {count}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a high-accuracy YOLO classifier for banknotes")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("dataset"),
        help="Root folder with train/valid/test subfolders (classification layout)",
    )
    parser.add_argument(
        "--prepared-data",
        type=Path,
        default=Path("prepared_datasets/denomination"),
        help="Generated clean train/val/test dataset used by Ultralytics",
    )
    parser.add_argument(
        "--keep-variants",
        action="store_true",
        help="Keep labels like '10' and '10 new' separate instead of merging by denomination",
    )
    parser.add_argument(
        "--no-balance-train",
        action="store_true",
        help="Do not repeat minority-class training images in the prepared dataset",
    )
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Use --prepared-data as-is without rebuilding it from --data",
    )
    parser.add_argument(
        "--negative-source",
        action="append",
        type=Path,
        default=None,
        help="Image file or folder used to generate no-banknote negative samples. Repeatable.",
    )
    parser.add_argument(
        "--hard-case-source",
        action="append",
        type=Path,
        default=None,
        help="Folder of extra real camera positives, usually assets/hard_cases/<denomination>. Repeatable.",
    )
    parser.add_argument(
        "--negative-class-name",
        type=str,
        default="none",
        help="Class name for frames/images that do not contain a banknote",
    )
    parser.add_argument(
        "--negative-samples-per-image",
        type=int,
        default=180,
        help="Random no-banknote crops to generate per negative source image",
    )
    parser.add_argument(
        "--partial-positive-samples-per-image",
        type=int,
        default=2,
        help="Partial banknote crops to generate per real banknote image for half-note recognition",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n-cls.pt",
        help="Base classification checkpoint (e.g., yolov8s-cls.pt, yolov8m-cls.pt, yolov8l-cls.pt)",
    )
    parser.add_argument("--epochs", type=int, default=60, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=224, help="Training image size")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    parser.add_argument("--workers", type=int, default=0, help="Data loader workers")
    parser.add_argument("--device", type=str, default=None, help="Training device, such as cpu, mps, or 0")
    parser.add_argument("--cache", action="store_true", help="Cache images in RAM while training")
    parser.add_argument(
        "--freeze",
        type=int,
        default=None,
        help="Freeze the first N layers for faster transfer learning",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("runs/classify"),
        help="Root directory for training outputs",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="currency-denomination",
        help="Run name under the project directory",
    )
    parser.add_argument(
        "--export-onnx",
        action="store_true",
        help="Export the best model to ONNX after training",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data if args.data.is_absolute() else PROJECT_ROOT / args.data
    if not data_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {data_root}")

    prepared_root = (
        args.prepared_data if args.prepared_data.is_absolute() else PROJECT_ROOT / args.prepared_data
    )
    negative_sources = args.negative_source or [Path("assets/negative_sources")]
    hard_case_sources = args.hard_case_source or [Path("assets/hard_cases")]
    if not args.skip_prepare:
        prepare_dataset(
            source_root=data_root,
            prepared_root=prepared_root,
            keep_variants=args.keep_variants,
            balance_train=not args.no_balance_train,
            negative_sources=[
                source if source.is_absolute() else PROJECT_ROOT / source
                for source in negative_sources
            ],
            hard_case_sources=[
                source if source.is_absolute() else PROJECT_ROOT / source
                for source in hard_case_sources
            ],
            negative_class_name=args.negative_class_name,
            negative_samples_per_image=args.negative_samples_per_image,
            partial_positive_samples_per_image=args.partial_positive_samples_per_image,
            seed=args.seed,
            image_size=args.imgsz,
        )

    model = YOLO(args.model)
    project_root = args.project if args.project.is_absolute() else PROJECT_ROOT / args.project
    train_kwargs = {
        "data": str(prepared_root),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "workers": args.workers,
        "project": str(project_root),
        "name": args.name,
        "exist_ok": True,
        "cache": args.cache,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "weight_decay": 0.0005,
        "cos_lr": True,
        "dropout": 0.1,
        "degrees": 12,
        "translate": 0.08,
        "scale": 0.2,
        "shear": 2,
        "perspective": 0.0005,
        "fliplr": 0.0,
        "hsv_h": 0.015,
        "hsv_s": 0.25,
        "hsv_v": 0.2,
        "erasing": 0.15,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device
    if args.freeze is not None:
        train_kwargs["freeze"] = args.freeze

    results = model.train(**train_kwargs)
    best_model_path = Path(results.save_dir) / "weights" / "best.pt"

    best_model = YOLO(str(best_model_path))
    best_model.val(
        data=str(prepared_root),
        split="test" if (prepared_root / "test").exists() else "val",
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
