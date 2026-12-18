#!/usr/bin/env python3
"""Build the image variants for the artifact experiments (brief 3.2) from the original images and the
annotation masks of 03_annotation_masks.py. Originals are read, never changed. Output files keep the original
file names (so every split file works unchanged) and are written as JPEG, quality 95.

Variants (--variants, comma-separated):
  q95          originals re-encoded at JPEG quality 95 (control for re-encoding; no masking)
  mask_all     every accepted annotation element filled (E5)
  mask_id      meteorite-number and other text lines filled; scale bars/values kept (E3)
  mask_scale   scale bars and scale values filled; text labels kept (E4)
  annot_only   everything EXCEPT the annotation mask filled (E6, E7)
  random_mask  control (E8): the annotation boxes are moved to random positions (seeded per image) that do not
               overlap the real annotations, and filled there; the real annotations stay visible
  gray         mask_all, then converted to grey (3 identical channels) (E9)
  colornorm    mask_all, then in CIE Lab: colour channels a*, b* shifted to the collection means (colour cast
               removed) and brightness L* scaled towards the collection mean with the gain capped to [0.5, 2] (E10)
  mask_all_um  mask_all, then resampled to a common physical scale of 9 um per pixel (needs --scale-csv; improvement step 3)

Fill: a constant colour per image, the median of that image's pixels outside the annotation mask. No inpainting.

    python3 04_make_masked_images.py --images-dir <orig> --masks-dir masks/ --elements annotation_elements.csv \
        --out-root <dir> --variants mask_all,annot_only,random_mask
"""
from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CHANNEL_STATS = None  # filled in main() for colornorm
CFG = {}


def boxes_mask(shape, boxes):
    m = np.zeros(shape[:2], np.uint8)
    for x, y, w, h in boxes:
        m[y:y + h, x:x + w] = 255
    return m


def fill(img, m, colour):
    out = img.copy()
    out[m > 0] = colour
    return out


def random_boxes(shape, boxes, avoid, seed):
    H, W = shape[:2]
    rng = np.random.default_rng(seed)
    placed = np.zeros((H, W), np.uint8)
    out = []
    for x, y, w, h in boxes:
        for _ in range(200):
            nx, ny = int(rng.integers(0, max(1, W - w))), int(rng.integers(0, max(1, H - h)))
            if not avoid[ny:ny + h, nx:nx + w].any() and not placed[ny:ny + h, nx:nx + w].any():
                out.append((nx, ny, w, h))
                placed[ny:ny + h, nx:nx + w] = 255
                break
    return out


TARGET_UM, MAX_UP, PATCH, MIN_SIDE = 9.0, 2.0, 224, 112


def to_common_scale(img, um):
    """Resample to TARGET_UM micrometres per pixel, so that one 224-px patch covers about 2 mm in every image.
    - unknown scale: the image is returned unchanged;
    - enlargement is limited to MAX_UP;
    - the short side is never reduced below MIN_SIDE (very high magnifications therefore stay finer than the target);
    - sides below 224 px are completed by mirroring the image, not with black, so the border does not reveal the magnification."""
    if um is None or not np.isfinite(um):
        return img
    h, w = img.shape[:2]
    f = max(min(um / TARGET_UM, MAX_UP), MIN_SIDE / min(h, w))
    if abs(f - 1) > .01:
        img = cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    ph, pw = max(0, PATCH - h), max(0, PATCH - w)
    if ph or pw:
        img = cv2.copyMakeBorder(img, ph // 2, ph - ph // 2, pw // 2, pw - pw // 2, cv2.BORDER_REFLECT)
    return img


def work(args):
    image_id, boxes_by_kind = args
    src = Path(CFG["images_dir"]) / image_id
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    mpath = Path(CFG["masks_dir"]) / (Path(image_id).stem + ".png")
    m_all = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE) if mpath.exists() else np.zeros(img.shape[:2], np.uint8)
    bg = img[m_all == 0] if (m_all == 0).any() else img.reshape(-1, 3)
    colour = np.median(bg, axis=0).astype(np.uint8)
    seed = int(hashlib.sha256(image_id.encode()).hexdigest()[:8], 16)
    res = {}
    for v in CFG["variants"]:
        if v == "q95":
            o = img
        elif v == "mask_all":
            o = fill(img, m_all, colour)
        elif v == "mask_id":
            o = fill(img, boxes_mask(img.shape, boxes_by_kind.get("sample_id", []) + boxes_by_kind.get("other_text", [])
                                     + boxes_by_kind.get("label_geometry", [])), colour)
        elif v == "mask_scale":
            o = fill(img, boxes_mask(img.shape, boxes_by_kind.get("scale_bar", []) + boxes_by_kind.get("scale_value", [])), colour)
        elif v == "annot_only":
            o = fill(img, 255 - m_all, colour)
        elif v == "random_mask":
            allb = sum(boxes_by_kind.values(), [])
            o = fill(img, boxes_mask(img.shape, random_boxes(img.shape, allb, m_all > 0, seed)), colour)
        elif v == "gray":
            g = cv2.cvtColor(fill(img, m_all, colour), cv2.COLOR_BGR2GRAY)
            o = cv2.merge([g, g, g])
        elif v == "colornorm":
            # CIE Lab: a*, b* shifted so their image means equal the collection means (removes colour casts);
            # L* scaled towards the collection mean with the gain capped to [0.5, 2] (no contrast stretching, so
            # near-black XPL images are not blown up into noise)
            lab = cv2.cvtColor(fill(img, m_all, colour), cv2.COLOR_BGR2LAB).astype(np.float32)
            keep = m_all == 0
            px = lab[keep] if keep.any() else lab.reshape(-1, 3)
            mu = px.mean(0)
            gain = float(np.clip(CFG["lab_mean"][0] / max(mu[0], 1e-3), 0.5, 2.0))
            lab[..., 0] = np.clip(lab[..., 0] * gain, 0, 255)
            lab[..., 1:] = np.clip(lab[..., 1:] - mu[1:] + CFG["lab_mean"][1:], 0, 255)
            o = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
        elif v == "mask_all_um":
            o = to_common_scale(fill(img, m_all, colour), CFG["um_per_px"].get(image_id))
        else:
            raise ValueError(v)
        dst = Path(CFG["out_root"]) / v / image_id
        cv2.imwrite(str(dst), o, [cv2.IMWRITE_JPEG_QUALITY, 95])
        res[v] = float((o != img).any(axis=2).mean()) if o.shape == img.shape else float((m_all > 0).mean())
    return image_id, res


def _init(cfg):
    CFG.update(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--masks-dir", required=True)
    ap.add_argument("--elements", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--variants", default="q95,mask_all,mask_id,mask_scale,annot_only,random_mask,gray,colornorm")
    ap.add_argument("--scale-csv", default=None, help="physical_scale.csv of 09_physical_scale.py (for mask_all_um)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    variants = a.variants.split(",")
    um = {}
    if "mask_all_um" in variants:
        if not a.scale_csv:
            ap.error("mask_all_um needs --scale-csv")
        um = {r.image_id: float(r.um_per_px) for r in pd.read_csv(a.scale_csv).itertuples()}
    for v in variants:
        (Path(a.out_root) / v).mkdir(parents=True, exist_ok=True)
    E = pd.read_csv(a.elements, keep_default_na=False)
    E = E[E.kind != "rejected"]
    by = {}
    for r in E.itertuples(index=False):
        by.setdefault(r.image_id, {}).setdefault(r.kind, []).append((int(r.x), int(r.y), int(r.w), int(r.h)))
    ids = sorted(p.name for p in Path(a.images_dir).iterdir() if p.is_file())
    # collection-wide channel statistics for colornorm (from a fixed 500-image sample, BGR order)
    rng = np.random.default_rng(0)
    smp = rng.choice(ids, size=min(500, len(ids)), replace=False)
    px = []
    for i in smp:
        im = cv2.imread(str(Path(a.images_dir) / i), cv2.IMREAD_REDUCED_COLOR_4)
        px.append(im.reshape(-1, 3)[::7])
    px = np.concatenate(px).astype(np.uint8)
    lab_px = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    cfg = {"images_dir": a.images_dir, "masks_dir": a.masks_dir, "out_root": a.out_root, "variants": variants,
           "lab_mean": lab_px.mean(0), "um_per_px": um}
    print("collection mean (OpenCV 8-bit Lab)", cfg["lab_mean"].round(1))
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(cfg,)) as ex:
        for image_id, res in ex.map(work, [(i, by.get(i, {})) for i in ids], chunksize=16):
            rows.append({"image_id": image_id, **{f"changed_fraction_{k}": round(v, 5) for k, v in res.items()}})
    R = pd.DataFrame(rows)
    R.to_csv(Path(a.out_root) / "variant_changed_fraction.csv", index=False)
    print(R.drop(columns="image_id").describe().round(4).to_string())


if __name__ == "__main__":
    main()
