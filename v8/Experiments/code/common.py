"""Shared helpers for the reruns.

Covers:
- loading the ANSMET metadata;
- rebuilding the splits exactly as the original notebooks did;
- finding image files;
- metrics;
- run manifests (settings, package versions, GPU, timings).

Nothing in this module needs a GPU.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import platform
import random
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SPLITS_DIR = HERE / "splits"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Same priority order as patch_swin_pipeline.ipynb, cell 8 (_extract_raw_image_name).
_PRIORITY_KEYS = ["filename", "file", "path", "url", "image_url", "imageUrl", "src",
                  "name", "filepath", "relative_path"]


# --------------------------------------------------------------------------- data
def load_dataset_json(path: str | Path) -> dict:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    if "samples" not in data:
        raise ValueError(f"{path} has no 'samples' key")
    return data


def _raw_ref(img: dict) -> str:
    for k in _PRIORITY_KEYS:
        v = img.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def ts_records(dataset: dict) -> pd.DataFrame:
    """Thin-section records exactly as patch_swin_pipeline.ipynb cell 8 builds them (before de-duplication)."""
    rows = []
    for s in dataset["samples"]:
        coarse = str(s.get("class1name", "")).strip()
        fine = str(s.get("classification", "")).strip()
        if not coarse or not fine:
            continue
        for im in s.get("images", []):
            if im.get("image_category", "") != "ts":
                continue
            raw = _raw_ref(im)
            if not raw:
                continue
            parsed = urlparse(raw)
            image_id = Path(parsed.path).name if parsed.path else Path(raw).name
            rows.append({
                "image_id": image_id,
                "image_file": im.get("image_file", ""),
                "sample_number": s.get("sample_number") or s.get("sample_id"),
                "coarse_label": coarse,
                "fine_label": fine,
            })
    return pd.DataFrame(rows)


def _stratified_70_15_15(df: pd.DataFrame, seed: int, allow_fallback: bool) -> pd.DataFrame:
    """Split logic of patch_swin_pipeline.ipynb cell 9 (and low_samples_training.ipynb cell 9).

    - Classes with fewer than 2 images go to train only.
    - The rest is split 70/15/15, stratified by fine label, with random_state=seed.
    - low_samples_training falls back to an unstratified split if stratification fails (allow_fallback).
    """
    from sklearn.model_selection import train_test_split

    counts = df["fine_label"].value_counts()
    rare_mask = df["fine_label"].isin(counts[counts < 2].index)
    df_rare, df_common = df[rare_mask].copy(), df[~rare_mask].copy()
    try:
        trainval, test = train_test_split(df_common, test_size=0.15,
                                          stratify=df_common["fine_label"], random_state=seed)
        train, val = train_test_split(trainval, test_size=0.15 / 0.85,
                                      stratify=trainval["fine_label"], random_state=seed)
    except ValueError:
        if not allow_fallback:
            raise
        trainval, test = train_test_split(df_common, test_size=0.15, random_state=seed)
        train, val = train_test_split(trainval, test_size=0.15 / 0.85, random_state=seed)
    train = pd.concat([train, df_rare])
    return pd.concat([train.assign(split="train"), val.assign(split="val"),
                      test.assign(split="test")]).reset_index(drop=True)


def build_swin_splits(dataset: dict, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Return the three nested Swin-family splits.

    min50 : the split of the reported Swin model (patch_swin_pipeline.ipynb, >= 50 images per type).
    rare  : the split of the DenseNet rare-class run (low_samples_training.ipynb, <= 50 images per type).
    all   : min50 + rare (all 173 types); its test set contains the 885 min50 test images.
    min100: min50 restricted to types with >= 100 images; its test set is a subset of the 885.
    """
    df = ts_records(dataset).drop_duplicates(subset="image_id").reset_index(drop=True)
    counts = df["fine_label"].value_counts()
    keep50 = counts[counts >= 50].index
    rare = counts[counts <= 50].index          # low_samples_training uses "<= MAX_CLASS_SUPPORT (50)"
    overlap = set(keep50) & set(rare)
    if overlap:
        raise RuntimeError(f"Types with exactly 50 images would be in both sets: {sorted(overlap)}")
    min50 = _stratified_70_15_15(df[df["fine_label"].isin(keep50)].reset_index(drop=True), seed, False)
    rare_split = _stratified_70_15_15(df[df["fine_label"].isin(rare)].reset_index(drop=True), seed, True)
    all_split = pd.concat([min50.assign(subset="min50"), rare_split.assign(subset="rare")]).reset_index(drop=True)
    keep100 = counts[counts >= 100].index
    min100 = min50[min50["fine_label"].isin(keep100)].reset_index(drop=True)
    return {"swin_min50": min50, "swin_min100": min100, "swin_all": all_split, "densenet_rare": rare_split}


def build_vlm_8020(dataset: dict, level: str = "fine", seed: int = 3407, train_frac: float = 0.8) -> pd.DataFrame:
    """The single-stage VLM split (Antarctic_Meteorite_Unsloth_Vision_Finetune.ipynb, cell 4).

    The notebook shuffles the list of (sample, image) pairs with random.Random(3407).shuffle.
    Shuffling a list of indices of the same length gives the same permutation.
    It does NOT de-duplicate, so the 5 duplicate listings stay in.
    """
    pairs = []
    for s in dataset["samples"]:
        label = (s.get("class1name") if level == "coarse" else s.get("classification")) or ""
        if not label.strip():
            continue
        for im in s.get("images", []):
            if im.get("image_category") == "ts" and im.get("image_file"):
                pairs.append({
                    "image_id": im["image_file"],
                    "image_file": im["image_file"],
                    "sample_number": s.get("sample_number") or s.get("sample_id"),
                    "coarse_label": (s.get("class1name") or "").strip(),
                    "fine_label": (s.get("classification") or "").strip(),
                })
    order = list(range(len(pairs)))
    random.Random(seed).shuffle(order)
    split_idx = int(train_frac * len(order))
    rows = []
    for pos, i in enumerate(order):
        r = dict(pairs[i])
        r["order"] = pos
        r["split"] = "train" if pos < split_idx else "test"
        rows.append(r)
    return pd.DataFrame(rows)


def load_split(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    need = {"image_id", "coarse_label", "fine_label", "split"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return df


# --------------------------------------------------------------------------- images
def build_image_index(images_dir: str | Path) -> dict[str, str]:
    """Map lower-case file name and stem -> path, for every image under images_dir (recursive)."""
    index: dict[str, str] = {}
    for p in Path(images_dir).rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            for k in (p.name.lower(), p.stem.lower()):
                index.setdefault(k, str(p))
    return index


def resolve_paths(df: pd.DataFrame, images_dir: str | Path, allow_missing: bool = False) -> pd.DataFrame:
    index = build_image_index(images_dir)
    paths = []
    for _, r in df.iterrows():
        hit = None
        for key in (r.get("image_id", ""), r.get("image_file", "")):
            if key:
                hit = index.get(str(key).lower()) or index.get(Path(str(key)).stem.lower())
                if hit:
                    break
        paths.append(hit)
    df = df.copy()
    df["image_path"] = paths
    missing = df[df["image_path"].isna()]
    if len(missing):
        msg = f"{len(missing)} of {len(df)} images not found under {images_dir}, e.g. {missing['image_id'].head(5).tolist()}"
        if not allow_missing:
            raise FileNotFoundError(msg + "  (pass --allow-missing to drop them, but then the split is no longer the reported one)")
        print("WARNING:", msg, "-> dropped")
        df = df[df["image_path"].notna()].reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- metrics
def classification_metrics(y_true, y_pred, prefix: str = "") -> dict:
    """Accuracy plus macro and weighted scores.

    macro_*            : sklearn default labels = classes in y_true OR y_pred (patch_swin_pipeline.ipynb convention).
    macro_*_true_labels: classes in y_true only (Antarctic_Model_Evaluation.ipynb convention).
    """
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    y_true = list(map(str, y_true))
    y_pred = list(map(str, y_pred))
    true_labels = sorted(set(y_true))
    out = {"n": len(y_true), "accuracy": accuracy_score(y_true, y_pred)}
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    out.update(macro_precision=p, macro_recall=r, macro_f1=f)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=true_labels, average="macro", zero_division=0)
    out.update(macro_precision_true_labels=p, macro_recall_true_labels=r, macro_f1_true_labels=f)
    _, _, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=true_labels, average="weighted", zero_division=0)
    out["weighted_f1"] = f
    out = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}
    return {f"{prefix}{k}": v for k, v in out.items()}


def per_class_table(y_true, y_pred) -> pd.DataFrame:
    from sklearn.metrics import precision_recall_fscore_support

    y_true = list(map(str, y_true))
    y_pred = list(map(str, y_pred))
    labels = sorted(set(y_true))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({"label": labels, "precision": np.round(p, 4), "recall": np.round(r, 4),
                         "f1": np.round(f, 4), "support": s}).sort_values("support", ascending=False)


# --------------------------------------------------------------------------- run records
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def environment_info() -> dict:
    from importlib import metadata

    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    for dist in ["torch", "torchvision", "timm", "transformers", "peft", "trl", "unsloth",
                 "bitsandbytes", "triton", "scikit-learn", "numpy", "pandas", "pillow"]:
        try:
            info[dist] = metadata.version(dist)   # reads the installed version without importing the package
        except metadata.PackageNotFoundError:
            info[dist] = None
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
            info["cuda"] = torch.version.cuda
        else:
            info["gpu"] = None
    except ImportError:
        pass
    return info


class Timer:
    def __init__(self):
        self.t0 = time.time()
        self.marks: dict[str, float] = {}

    def mark(self, name: str) -> None:
        self.marks[name] = round(time.time() - self.t0, 1)


def write_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def default_num_workers() -> int:
    return max(0, min(8, (os.cpu_count() or 1) - 1))


def standard_predictions(image_ids, **cols) -> pd.DataFrame:
    """One row per test image with true_/pred_ columns, read by summarize.py."""
    df = pd.DataFrame({"image_id": list(image_ids)})
    for k, v in cols.items():
        df[k] = list(v)
    return df
