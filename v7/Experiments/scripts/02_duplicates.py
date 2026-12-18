#!/usr/bin/env python3
"""Exact and near-duplicate detection across the 7,555 thin-section images (brief 2.1, item 5).

    python3 02_duplicates.py --image-table audit/image_table.csv --images-dir <flat folder> --out-dir dup/

Method:
- exact duplicates: SHA-256 of the file bytes;
- near duplicates: 64-bit perceptual hash (pHash, DCT of a 32x32 grey image) and 64-bit difference hash
  (dHash), each also computed on the image rotated by 90/180/270 degrees and mirrored, so a rotated or
  flipped copy is caught. A pair is a candidate when min pHash distance <= 12 AND min dHash distance <= 14.
- every candidate pair is then checked with the Pearson correlation of 64x64 grey thumbnails in the best
  matching orientation; pairs with r >= 0.90 are recorded as near duplicates.

Thresholds were fixed before looking at the cross-meteorite results. Output pairs are for manual review;
the split builder groups every recorded pair (exact or near) into one connected component.

Writes: image_hashes.csv, duplicate_pairs.csv (all candidates with scores and a 'near_duplicate' flag).
"""
from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ORIENT = [lambda a: a, lambda a: np.rot90(a, 1), lambda a: np.rot90(a, 2), lambda a: np.rot90(a, 3),
          lambda a: a[:, ::-1], lambda a: np.rot90(a[:, ::-1], 1), lambda a: np.rot90(a[:, ::-1], 2),
          lambda a: np.rot90(a[:, ::-1], 3)]


def _bits_to_int(bits: np.ndarray) -> int:
    v = 0
    for b in bits.ravel():
        v = (v << 1) | int(b)
    return v


def phash(g: np.ndarray) -> int:
    s = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(s)[:8, :8].ravel()[1:]  # drop DC term -> 63 bits
    return _bits_to_int(d > np.median(d))


def dhash(g: np.ndarray) -> int:
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    return _bits_to_int(s[:, 1:] > s[:, :-1])


def describe(path: str):
    raw = Path(path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if arr is None:
        return sha, None, None, None, None, None
    h, w = arr.shape
    # crop to the central square so that a rotated copy of a non-square image still matches
    m = min(h, w)
    sq = arr[(h - m) // 2:(h - m) // 2 + m, (w - m) // 2:(w - m) // 2 + m]
    ph = [phash(np.ascontiguousarray(f(sq))) for f in ORIENT]
    dh = [dhash(np.ascontiguousarray(f(sq))) for f in ORIENT]
    thumb = cv2.resize(sq, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    return sha, ph, dh, thumb, w * 4, h * 4


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64)
    c = np.zeros(x.shape, dtype=np.uint8)
    for shift in range(0, 64, 8):
        c += _POP8[((x >> np.uint64(shift)) & np.uint64(255)).astype(np.int64)]
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-table", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    t = pd.read_csv(a.image_table, dtype=str, keep_default_na=False)
    paths = [str(Path(a.images_dir) / i) for i in t.image_id]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(describe, paths, chunksize=32))
    t["sha256"] = [r[0] for r in res]
    t["width"] = [r[4] for r in res]
    t["height"] = [r[5] for r in res]
    ok = np.array([r[1] is not None for r in res])
    print("unreadable images:", int((~ok).sum()))
    PH = np.array([r[1] for r in res], dtype=np.uint64)  # n x 8 orientations
    DH = np.array([r[2] for r in res], dtype=np.uint64)
    TH = np.stack([r[3] for r in res])
    t["phash"] = [format(int(p[0]), "016x") for p in PH]
    t["dhash"] = [format(int(p[0]), "016x") for p in DH]
    t[["image_id", "meteorite_id", "fine_label", "illumination", "sha256", "phash", "dhash", "width", "height"]].to_csv(
        out / "image_hashes.csv", index=False)

    n = len(t)
    pairs = []
    # exact duplicates
    for sha, g in t.groupby("sha256"):
        if len(g) > 1:
            idx = list(g.index)
            for i in range(len(idx)):
                for j in range(i + 1, len(idx)):
                    pairs.append((idx[i], idx[j], 0, 0, 1.0, "exact"))
    # near duplicates: compare orientation 0 of i with all 8 orientations of j
    for i in range(n - 1):
        pd_ = popcount64(PH[i, 0] ^ PH[i + 1:, :]).min(axis=1)
        dd_ = popcount64(DH[i, 0] ^ DH[i + 1:, :]).min(axis=1)
        cand = np.where((pd_ <= 12) & (dd_ <= 14))[0]
        for c in cand:
            j = i + 1 + c
            if t.sha256[i] == t.sha256[j]:
                continue
            a0 = TH[i] - TH[i].mean()
            best = -1.0
            for f in ORIENT:
                b = np.ascontiguousarray(f(TH[j]))
                b = b - b.mean()
                den = np.sqrt((a0 * a0).sum() * (b * b).sum())
                if den > 0:
                    best = max(best, float((a0 * b).sum() / den))
            pairs.append((i, j, int(pd_[c]), int(dd_[c]), best, "near" if best >= 0.90 else "candidate"))
    P = pd.DataFrame(pairs, columns=["i", "j", "phash_dist", "dhash_dist", "thumb_corr", "kind"])
    for side in ("i", "j"):
        for col in ("image_id", "meteorite_id", "fine_label", "illumination"):
            P[f"{col}_{side}"] = t.loc[P[side], col].values
    P["same_meteorite"] = P.meteorite_id_i == P.meteorite_id_j
    P["near_duplicate"] = P.kind.isin(["exact", "near"])
    P.drop(columns=["i", "j"]).to_csv(out / "duplicate_pairs.csv", index=False)
    print(P.groupby(["kind", "same_meteorite"]).size().to_string())
    x = P[P.near_duplicate & ~P.same_meteorite]
    print(f"\ncross-meteorite exact/near duplicates: {len(x)} pairs")
    print(x[["image_id_i", "meteorite_id_i", "fine_label_i", "image_id_j", "meteorite_id_j", "fine_label_j",
             "phash_dist", "dhash_dist", "thumb_corr", "kind"]].to_string(index=False))


if __name__ == "__main__":
    main()
