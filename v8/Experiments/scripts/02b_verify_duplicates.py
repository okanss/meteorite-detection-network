#!/usr/bin/env python3
"""Geometric verification of the duplicate candidates from 02_duplicates.py.

Hash and thumbnail similarity cannot tell a copy of the same field of view from two different but similarly
textured sections (dark CM-chondrite matrix gives many such pairs). Each candidate pair is therefore checked
with SIFT keypoints (images reduced to 1,024 px on the long side), Lowe's ratio test (0.75) and a RANSAC
homography (reprojection error 5 px). A pair counts as the same field of view when it has >= 40 RANSAC
inliers and an inlier ratio >= 0.25 of the ratio-test matches. These thresholds were fixed in advance;
images of the same physical section at the same position give hundreds of inliers, unrelated images
typically fewer than 15. With --masks-dir, keypoints inside the (dilated) annotation masks are ignored, so that
identical burned-in labels and scale bars cannot create matches between different meteorites.

    python3 02b_verify_duplicates.py --pairs dup/duplicate_pairs.csv --images-dir <folder> --out dup/duplicate_pairs_verified.csv
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IMAGES = ""
MASKS = ""


def load(name: str):
    """Grey image reduced to <= 1,024 px, and a keypoint mask (255 = usable) that excludes the annotation mask."""
    g = cv2.imread(str(Path(IMAGES) / name), cv2.IMREAD_GRAYSCALE)
    km = np.full(g.shape, 255, np.uint8)
    if MASKS:
        am = cv2.imread(str(Path(MASKS) / (Path(name).stem + ".png")), cv2.IMREAD_GRAYSCALE)
        if am is not None and am.shape == g.shape:
            km[cv2.dilate(am, np.ones((9, 9), np.uint8)) > 0] = 0
    s = 1024 / max(g.shape)
    if s < 1:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        km = cv2.resize(km, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
    return g, km


def verify(args):
    a, b = args
    sift = cv2.SIFT_create(nfeatures=3000)
    ga, ma = load(a)
    gb, mb = load(b)
    ka, da = sift.detectAndCompute(ga, ma)
    kb, db = sift.detectAndCompute(gb, mb)
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return 0, 0, 0
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 8:
        return len(good), 0, 0.0
    pa = np.float32([ka[g.queryIdx].pt for g in good])
    pb = np.float32([kb[g.trainIdx].pt for g in good])
    H, mask = cv2.findHomography(pa, pb, cv2.RANSAC, 5.0)
    inl = int(mask.sum()) if mask is not None else 0
    return len(good), inl, inl / len(good)


def main():
    global IMAGES
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--masks-dir", default="", help="annotation masks; keypoints inside them are ignored")
    a = ap.parse_args()
    IMAGES = a.images_dir
    P = pd.read_csv(a.pairs)
    todo = P[P.kind != "exact"]
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.images_dir, a.masks_dir)) as ex:
        res = list(ex.map(verify, zip(todo.image_id_i, todo.image_id_j), chunksize=8))
    P["sift_matches"] = np.nan
    P["ransac_inliers"] = np.nan
    P["inlier_ratio"] = np.nan
    P.loc[todo.index, ["sift_matches", "ransac_inliers", "inlier_ratio"]] = np.array(res, dtype=float)
    P["same_field_of_view"] = (P.kind == "exact") | ((P.ransac_inliers >= 40) & (P.inlier_ratio >= 0.25))
    P.to_csv(a.out, index=False)
    print(P.groupby(["kind", "same_meteorite", "same_field_of_view"]).size().to_string())
    x = P[P.same_field_of_view & ~P.same_meteorite]
    print(f"\ncross-meteorite pairs showing the same field of view: {len(x)}")
    print(x[["image_id_i", "meteorite_id_i", "fine_label_i", "image_id_j", "meteorite_id_j", "fine_label_j",
             "thumb_corr", "ransac_inliers", "inlier_ratio"]].to_string(index=False))
    print("\ninlier distribution, cross-meteorite candidates:",
          P[~P.same_meteorite & (P.kind != "exact")].ransac_inliers.describe().round(1).to_dict())
    print("inlier distribution, same-meteorite candidates:",
          P[P.same_meteorite & (P.kind != "exact")].ransac_inliers.describe().round(1).to_dict())


def _init(d, m=""):
    global IMAGES, MASKS
    IMAGES, MASKS = d, m


if __name__ == "__main__":
    main()
