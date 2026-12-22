#!/usr/bin/env python3
"""v9 image variants (V9_Protocol.md, 'Fixed for every experiment'). Originals are read, never changed; every output is written
the same way: OpenCV decode, JPEG quality 95, 4:4:4 chroma (no colour subsampling), same file name.
  orig444   the original image re-encoded
  mask444   the corrected v9 mask filled with the median colour of the image's other pixels (no inpainting)
Masks: one binary PNG per image, <stem>.png, 0 = keep, > 0 = fill (--masks-dir; --fallback-masks-dir is used for an image that has
no corrected mask, and such images are listed in the summary). Needs OpenCV >= 4.5.5 (IMWRITE_JPEG_SAMPLING_FACTOR).

    python3 -I v9_variants.py --images-dir <orig> --masks-dir masks_v9/masks --out-root <variants> --variants orig444,mask444
"""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
PARAMS = [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
CFG = {}


def one(src):
    src = Path(src); stem = src.stem; img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        return {"image_id": src.name, "error": "unreadable"}
    m, used = None, ""
    for d, tag in ((CFG["masks"], "corrected"), (CFG.get("fallback"), "fallback")):
        if d and (Path(d) / f"{stem}.png").exists():
            m = cv2.imread(str(Path(d) / f"{stem}.png"), cv2.IMREAD_GRAYSCALE); used = tag; break
    row = {"image_id": src.name, "mask_source": used or "none", "error": ""}
    for v in CFG["variants"]:
        if v == "orig444":
            o = img
        elif v == "mask444":
            if m is None:
                row["error"] = "no mask"; continue
            if m.shape != img.shape[:2]:
                m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            keep = m == 0; colour = np.median(img[keep] if keep.any() else img.reshape(-1, 3), axis=0).astype(np.uint8)
            o = img.copy(); o[~keep] = colour; row["mask_fraction"] = float((~keep).mean())
        else:
            raise ValueError(v)
        dst = Path(CFG["out"]) / v / src.name
        ok, buf = cv2.imencode(".jpg", o, PARAMS)
        if not ok:
            row["error"] = f"encode failed {v}"; continue
        dst.write_bytes(buf.tobytes()); row[f"sha256_{v}"] = hashlib.sha256(buf.tobytes()).hexdigest()
    return row


def _init(cfg):
    CFG.update(cfg)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--images-dir", required=True); ap.add_argument("--masks-dir", required=True); ap.add_argument("--fallback-masks-dir", default="")
    ap.add_argument("--out-root", required=True); ap.add_argument("--variants", default="orig444,mask444"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); vs = a.variants.split(",")
    for v in vs:
        (Path(a.out_root) / v).mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(a.images_dir).rglob("*") if p.is_file() and p.suffix.lower() in EXTS and not p.name.startswith("."))
    if a.limit:
        files = files[:a.limit]
    cfg = {"masks": a.masks_dir, "fallback": a.fallback_masks_dir, "variants": vs, "out": a.out_root}
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(cfg,)) as ex:
        rows = list(ex.map(one, map(str, files), chunksize=16))
    S = pd.DataFrame(rows); S.to_csv(Path(a.out_root) / f"v9_variants_summary_{'_'.join(vs)}.csv", index=False)
    print(f"{len(S)} images; errors: {int((S.error != '').sum())}; mask source: {S.mask_source.value_counts().to_dict()}")
    if (S.error != "").any():
        raise SystemExit("some images failed: see the summary file")


if __name__ == "__main__":
    main()
