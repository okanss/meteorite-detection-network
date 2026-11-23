from __future__ import annotations

import json
import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parent.parent / "patch_swin"))
from patch_swin_pipeline.data import load_dataset  # noqa: E402
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class GalleryItem:
    image_path: Path
    image_file: str
    sample_id: str | None
    coarse_label: str | None
    fine_label: str | None
    image_category: str | None


def _load_dataset_items(dataset_json: Path, images_dir: Path, image_category: str) -> list[GalleryItem]:
    payload = load_dataset(dataset_json)

    items: list[GalleryItem] = []
    for sample in payload.get("samples", []):
        sample_id = str(sample.get("sample_id") or "").strip()
        coarse = str(sample.get("class1name") or "").strip() or None
        fine = str(sample.get("classification") or "").strip() or None
        for image in sample.get("images", []):
            category = str(image.get("image_category") or "").strip().lower()
            if category != image_category:
                continue
            image_file = str(image.get("image_file") or "").strip()
            if not image_file:
                continue
            image_path = images_dir / image_file
            if not image_path.exists():
                continue
            items.append(
                GalleryItem(
                    image_path=image_path,
                    image_file=image_file,
                    sample_id=sample_id or None,
                    coarse_label=coarse,
                    fine_label=fine,
                    image_category=category,
                )
            )
    return items


def _scan_dir(images_dir: Path) -> list[GalleryItem]:
    items: list[GalleryItem] = []
    for path in sorted(images_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            items.append(
                GalleryItem(
                    image_path=path,
                    image_file=path.name,
                    sample_id=None,
                    coarse_label=None,
                    fine_label=None,
                    image_category=None,
                )
            )
    return items


def load_gallery_items(images_dir: Path, dataset_json: Path | None, image_category: str = "ts") -> list[GalleryItem]:
    if dataset_json is not None and dataset_json.exists():
        return _load_dataset_items(dataset_json, images_dir, image_category=image_category)
    if images_dir.exists():
        return _scan_dir(images_dir)
    return []


def unique_values(values: Iterable[str | None]) -> list[str]:
    cleaned = sorted({v for v in values if v})
    return cleaned
