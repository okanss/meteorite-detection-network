from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class ImageRecord:
    sample_id: str
    image_file: str
    image_path: Path
    coarse_label: str
    fine_label: str
    image_category: str = "ts"


@dataclass(frozen=True)
class PatchExample:
    sample_id: str
    image_file: str
    image_path: Path
    coarse_label: str
    fine_label: str
    patch_index: int
    left: int
    top: int
    width: int
    height: int
    image_category: str = "ts"


def load_dataset(dataset_json: Path) -> dict:
    if dataset_json.suffix == ".gz":
        import gzip

        with gzip.open(dataset_json, "rt", encoding="utf-8") as f:
            return json.load(f)
    with dataset_json.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_image_path(images_dir: Path, image_file: str) -> Path:
    candidate = Path(image_file)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    return images_dir / image_file


def build_image_records(dataset_json: Path, images_dir: Path, image_category: str = "ts") -> list[ImageRecord]:
    payload = load_dataset(dataset_json)
    records: list[ImageRecord] = []
    missing: list[str] = []

    for sample in payload.get("samples", []):
        sample_id = str(sample.get("sample_id") or "").strip()
        coarse = str(sample.get("class1name") or "").strip()
        fine = str(sample.get("classification") or "").strip()
        if not sample_id or not coarse or not fine:
            continue

        for image in sample.get("images", []):
            if str(image.get("image_category") or "").strip().lower() != image_category:
                continue
            image_file = str(image.get("image_file") or "").strip()
            if not image_file:
                continue
            image_path = resolve_image_path(images_dir, image_file)
            if not image_path.exists():
                missing.append(str(image_path))
                continue
            records.append(
                ImageRecord(
                    sample_id=sample_id,
                    image_file=image_file,
                    image_path=image_path,
                    coarse_label=coarse,
                    fine_label=fine,
                    image_category=image_category,
                )
            )

    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(
            "One or more thin-section images were not found on disk. Missing examples:\n"
            f"{preview}\n"
            "Set HMP_IMAGES_DIR correctly or provide HMP_IMAGES_ZIP."
        )

    return records


def group_by_sample(records: Iterable[ImageRecord]) -> dict[str, list[ImageRecord]]:
    grouped: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        grouped[record.sample_id].append(record)
    return grouped


def split_by_sample(
    records: list[ImageRecord],
    seed: int,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> tuple[list[ImageRecord], list[ImageRecord], list[ImageRecord]]:
    grouped = group_by_sample(records)
    label_to_samples: dict[str, list[str]] = defaultdict(list)
    for sample_id, sample_records in grouped.items():
        label_to_samples[sample_records[0].fine_label].append(sample_id)

    train_ids: set[str] = set()
    val_ids: set[str] = set()
    test_ids: set[str] = set()
    rng = random.Random(seed)

    for label, sample_ids in label_to_samples.items():
        ids = sample_ids[:]
        rng.shuffle(ids)
        n = len(ids)

        if n == 1:
            train_ids.add(ids[0])
            continue
        if n == 2:
            train_ids.add(ids[0])
            test_ids.add(ids[1])
            continue

        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio))
        if n_train + n_val >= n:
            n_val = max(1, n - n_train - 1)
        if n_train + n_val >= n:
            n_train = max(1, n - n_val - 1)

        train_ids.update(ids[:n_train])
        val_ids.update(ids[n_train : n_train + n_val])
        test_ids.update(ids[n_train + n_val :])

    # Any stragglers caused by small class counts are pushed into train.
    assigned = train_ids | val_ids | test_ids
    for sample_id in grouped:
        if sample_id not in assigned:
            train_ids.add(sample_id)

    def collect(ids: set[str]) -> list[ImageRecord]:
        out: list[ImageRecord] = []
        for sample_id in ids:
            out.extend(grouped[sample_id])
        return out

    return collect(train_ids), collect(val_ids), collect(test_ids)


def _image_size(image_path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(image_path) as img:
        return img.size


def _sliding_positions(length: int, patch_size: int, stride: int) -> list[int]:
    if length <= patch_size:
        return [0]
    positions = list(range(0, max(length - patch_size, 0) + 1, stride))
    last = max(length - patch_size, 0)
    if positions[-1] != last:
        positions.append(last)
    return sorted(set(positions))


def _enumerate_boxes(width: int, height: int, patch_size: int, stride: int) -> list[tuple[int, int, int, int]]:
    xs = _sliding_positions(width, patch_size, stride)
    ys = _sliding_positions(height, patch_size, stride)
    boxes: list[tuple[int, int, int, int]] = []
    for top in ys:
        for left in xs:
            w = min(patch_size, width - left)
            h = min(patch_size, height - top)
            boxes.append((left, top, w, h))
    return boxes


def _stable_seed(seed: int, text: str) -> int:
    digest = hashlib.sha1(f"{seed}:{text}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _limit_boxes(
    boxes: list[tuple[int, int, int, int]],
    max_patches: int,
    seed: int,
    deterministic: bool,
) -> list[tuple[int, int, int, int]]:
    if max_patches <= 0 or len(boxes) <= max_patches:
        return boxes
    if deterministic:
        step = len(boxes) / max_patches
        selected = []
        for i in range(max_patches):
            selected.append(boxes[min(int(round(i * step)), len(boxes) - 1)])
        return selected
    rng = random.Random(seed)
    return rng.sample(boxes, max_patches)


def build_patch_examples(
    records: list[ImageRecord],
    patch_size: int,
    stride: int,
    max_patches: int,
    seed: int,
    deterministic: bool,
) -> list[PatchExample]:
    examples: list[PatchExample] = []
    for record in records:
        width, height = _image_size(record.image_path)
        boxes = _enumerate_boxes(width, height, patch_size, stride)
        boxes = _limit_boxes(
            boxes,
            max_patches=max_patches,
            seed=_stable_seed(seed, f"{record.sample_id}:{record.image_file}"),
            deterministic=deterministic,
        )
        for patch_index, (left, top, w, h) in enumerate(boxes):
            examples.append(
                PatchExample(
                    sample_id=record.sample_id,
                    image_file=record.image_file,
                    image_path=record.image_path,
                    coarse_label=record.coarse_label,
                    fine_label=record.fine_label,
                    patch_index=patch_index,
                    left=left,
                    top=top,
                    width=w,
                    height=h,
                    image_category=record.image_category,
                )
            )
    return examples


def make_label_map(values: Iterable[str]) -> tuple[dict[str, int], dict[int, str]]:
    labels = sorted({str(v).strip() for v in values if str(v).strip()})
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    return label_to_idx, idx_to_label


def filter_examples_for_labels(examples: list[PatchExample], fine_labels: set[str], coarse_labels: set[str]) -> list[PatchExample]:
    return [ex for ex in examples if ex.fine_label in fine_labels and ex.coarse_label in coarse_labels]


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def split_summary(train: list[ImageRecord], val: list[ImageRecord], test: list[ImageRecord]) -> dict[str, int]:
    return {"train_images": len(train), "val_images": len(val), "test_images": len(test)}
