#!/usr/bin/env python3
"""Contact sheets for the visual check of the annotation masks (mask shown in red over the image).

    python3 03c_mask_review_sheets.py --summary annotation_masks_final/annotation_summary_final.csv \
        --masks-dir annotation_masks_final/masks --images-dir <folder> --out-dir review/ --n 48 --seed 11

Writes review_random_{k}.jpg (random images, stratified by illumination), review_fallback.jpg (images whose ID
box came from a batch template) and review_nomask_id.jpg (images where the meteorite number was not masked),
plus review_list.csv with the image order of every sheet so the visual verdicts can be recorded per image.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def tile(img_path, mask_path, label, size=(320, 240)):
    c = cv2.imread(str(img_path))
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if m is not None and m.shape[:2] == c.shape[:2]:
        red = np.zeros_like(c); red[:] = (0, 0, 255)
        c = np.where(m[..., None] > 0, (0.45 * c + 0.55 * red).astype(np.uint8), c)
    c = cv2.resize(c, size, interpolation=cv2.INTER_AREA)
    cv2.rectangle(c, (0, 0), (size[0], 14), (0, 0, 0), -1)
    cv2.putText(c, label[:44], (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1)
    return c


def sheet(rows, a, name):
    tiles = [tile(Path(a.images_dir) / r.image_id, Path(a.masks_dir) / (Path(r.image_id).stem + ".png"),
                  f"{k} {r.image_id}") for k, r in enumerate(rows.itertuples())]
    if not tiles:
        return
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    img = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
    cv2.imwrite(str(Path(a.out_dir) / name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--masks-dir", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(a.summary, keep_default_na=False)
    per = max(1, a.n // 3)
    rnd = pd.concat([g.sample(min(per, len(g)), random_state=a.seed) for _, g in S.groupby("illumination") if _ in ("PPL", "XPL", "RL")])
    lists = []
    for k in range(0, len(rnd), 24):
        part = rnd.iloc[k:k + 24]
        sheet(part, a, f"review_random_{k // 24 + 1}.jpg")
        lists.append(part.assign(sheet=f"review_random_{k // 24 + 1}.jpg", pos=range(len(part))))
    fb = S[S.fallback_sample_id.astype(str) == "True"].sample(min(24, int((S.fallback_sample_id.astype(str) == "True").sum())), random_state=a.seed)
    sheet(fb, a, "review_fallback.jpg"); lists.append(fb.assign(sheet="review_fallback.jpg", pos=range(len(fb))))
    nm = S[S.id_masked.astype(str) != "True"]
    nm = nm.sample(min(24, len(nm)), random_state=a.seed)
    sheet(nm, a, "review_nomask_id.jpg"); lists.append(nm.assign(sheet="review_nomask_id.jpg", pos=range(len(nm))))
    pd.concat(lists)[["sheet", "pos", "image_id", "illumination", "has_sample_id", "fallback_sample_id", "has_scale_bar"]].to_csv(
        Path(a.out_dir) / "review_list.csv", index=False)
    print("sheets written to", a.out_dir)


if __name__ == "__main__":
    main()
