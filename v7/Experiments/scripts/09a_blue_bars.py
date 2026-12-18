#!/usr/bin/env python3
"""Measure the blue 200-um bar (an I-shaped mark in pure blue) on the whole-section scans ('30x', more than 1,000 px wide).
Writes image_id, blue_bar_px and the share of the bar covered by the annotation mask. Uses no class label.
    python3 09a_blue_bars.py --images-zip images.zip --dims dims.csv --masks-dir annotation_masks_final/masks --out scale/blue_bars.csv"""
import argparse
import zipfile
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import pandas as pd


def blue_bar(im):
    b, g, r = (im[..., k].astype(np.int16) for k in range(3))
    m = ((b > 170) & (g < 90) & (r < 90)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    best = None
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if 30 <= w <= 400 and 8 <= h <= w and area >= 3 * w:      # the I-beam: wide, low, with a bar through the middle
            mid = m[y + h // 2, x:x + w].mean()
            if mid > .9 and (best is None or area > best[4]):
                best = (x, y, w, h, area)
    return best


ap = argparse.ArgumentParser()
for k in ("--images-zip", "--dims", "--masks-dir", "--out"):
    ap.add_argument(k, required=True)
a = ap.parse_args()
d = pd.read_csv(a.dims)
ids = set(d[d.W > 1000].image_id)
rows = []
with zipfile.ZipFile(a.images_zip) as z:
    for m in z.infolist():
        n = PurePosixPath(m.filename).name
        if n not in ids or n.startswith("."):
            continue
        ids.discard(n)
        im = cv2.imdecode(np.frombuffer(z.read(m), np.uint8), 1)
        bb = blue_bar(im)
        cov = np.nan
        if bb:
            k = cv2.imread(str(Path(a.masks_dir) / (Path(n).stem + ".png")), 0)
            if k is not None and k.shape == im.shape[:2]:
                cov = float((k[bb[1]:bb[1] + bb[3], bb[0]:bb[0] + bb[2]] > 0).mean())
        rows.append({"image_id": n, "blue_bar_px": bb[2] if bb else np.nan, "mask_cover": cov})
pd.DataFrame(rows).to_csv(a.out, index=False)
