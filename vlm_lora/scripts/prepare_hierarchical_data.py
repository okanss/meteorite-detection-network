#!/usr/bin/env python3
"""Prepare hierarchical train/val/test splits for Antarctic meteorite VLM pipeline.

Outputs:
- data/splits/train.json
- data/splits/val.json
- data/splits/test.json

Each row contains:
- image_file
- class1name
- classification
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def build_rows(dataset: dict) -> list[dict]:
    rows: list[dict] = []
    for sample in dataset.get("samples", []):
        coarse = str(sample.get("class1name") or "").strip()
        fine = str(sample.get("classification") or "").strip()
        if not coarse or not fine:
            continue
        for im in sample.get("images", []):
            if im.get("image_category") != "ts":
                continue
            image_file = str(im.get("image_file") or "").strip()
            if not image_file:
                continue
            rows.append(
                {
                    "image_file": image_file,
                    "class1name": coarse,
                    "classification": fine,
                }
            )
    return rows


def split_rows(rows: list[dict], seed: int, train_ratio: float, val_ratio: float) -> tuple[list[dict], list[dict], list[dict]]:
    rng = random.Random(seed)
    rows2 = rows[:]
    rng.shuffle(rows2)

    n = len(rows2)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train = rows2[:n_train]
    val = rows2[n_train : n_train + n_val]
    test = rows2[n_train + n_val :]
    return train, val, test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("data/splits"))
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    args = ap.parse_args()

    with args.dataset_json.open("r", encoding="utf-8") as f:
        data = json.load(f)

    rows = build_rows(data)
    train, val, test = split_rows(rows, args.seed, args.train_ratio, args.val_ratio)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, chunk in [("train", train), ("val", val), ("test", test)]:
        p = args.out_dir / f"{name}.json"
        with p.open("w", encoding="utf-8") as f:
            json.dump(chunk, f, ensure_ascii=False, indent=2)

    print("rows:", len(rows))
    print("train:", len(train), "val:", len(val), "test:", len(test))


if __name__ == "__main__":
    main()
