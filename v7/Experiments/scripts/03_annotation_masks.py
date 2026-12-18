#!/usr/bin/env python3
"""Detect burned-in, non-petrographic annotations and save binary masks (brief 3.1).

Original images are never modified. For each image the script writes a PNG mask (255 = annotation) at the
image's own resolution and one row of a CSV that lists every detected element.

Procedure (deterministic; no learned model):
0. Search bands. Annotations in this collection sit in the top or bottom margin (meteorite number at the
   bottom left, scale bar and value at the bottom right; a few images carry them at the top). Only shapes whose
   centre lies in the top 18 % or bottom 30 % of the image are considered.
1. Overlay candidates. Annotation text and scale bars are drawn in flat, unsaturated white (sometimes grey with a
   dark outline, rarely black). White-polarity candidate pixels: (min(R,G,B) >= 225 and max-min <= 30), or
   (min(R,G,B) >= 150, max-min <= 45 and a white top-hat of the grey image >= 40, kernel = 12 % of the image
   height). Black polarity: max(R,G,B) <= 30 and max-min <= 20.
2. Shapes. Connected components of the candidate pixels are classified as
   - glyph: height 1.2-15 % of the image height, width <= 4 x height, fill 0.10-0.95;
   - bar:   a horizontal opening (kernel 3.5 % of the image width) keeps long horizontal strokes; components
            with height <= 4.5 % of the image height, width >= 3.5 % of the width and fill >= 0.6 are bars.
3. Text lines. Glyph boxes are drawn into a mask, dilated horizontally (5 % of the image height) and grouped
   by connected component; a line needs >= 2 glyphs of consistent height and must be wider than 1.2 x height.
   Images longer than 1,600 px are analysed on a reduced copy and the boxes scaled back. Passes: strict
   white; then local-contrast white and black only if the meteorite number has not been found yet.
   Each line (crop binarised by the candidate mask, upscaled to 64 px text height) is read by Tesseract 5; the
   line crops of one pass are stacked into one strip and read in one call (page-segmentation mode 4), and words
   are mapped back to their line by position. A line is accepted as annotation when the text
   - matches the image's own meteorite number (>= 60 % of its alphanumeric characters, in order, in a line of
     at most 2.5 x + 4 characters), or
   - matches a scale value (e.g. "1 mm", "200 um", "0.5mm"; "Imm"/"imm" are read as "1mm"), or
   - is white polarity, >= 3 glyphs, Tesseract confidence >= 60 and a run of >= 3 letters/digits (other labels).
   Black-polarity lines are accepted only on the first two criteria (dark minerals in XPL can look like text).
   - (geometry only, no OCR needed) is a white line of >= 4 glyphs of consistent height (coefficient of
     variation <= 0.35, glyph height 3.5-13 % of the image height) in the label zones (centre in the bottom 20 %
     or top 12 % of the image): kind 'label_geometry'.
5. Scale bars: white bars must lie in the label zones, be >= 6 % of the image width and <= 3.5 % of its height
   long/high, be >= 85 % filled with overlay white (min(R,G,B) >= 225; the local-contrast mask is allowed only
   next to an accepted scale value), and be >= 30 grey levels brighter than the rows just above and below (or lie
   next to an accepted scale value). Black bars are accepted only next to an accepted scale value. At most the
   two longest bars per image are kept, plus any bar next to an accepted scale value.
6. The mask is the union of accepted line and bar boxes, padded by 25 % of the line height (min 2 px).
   Masks are not inpainted; experiments fill them with a constant (see 04_make_masked_images.py).

    python3 03_annotation_masks.py --image-table audit/image_table.csv --images-dir <folder> --out-dir masks/
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SCALE_RE = re.compile(r"(^|\s|\W)([0-9Il|i!]+([.,]\d+)?)\s*(mm|um|µm|μm|pm|nm)\b", re.I)
SCALE_LOOSE = re.compile(r"\d\s*(mm|um|µm|μm)|(^|\s)(1|2|5|0\.5|200|500|100)\s*[mn]m", re.I)


def alnum(s: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", s.upper())


def id_match(text: str, sample_number: str) -> float:
    a, b = alnum(text), alnum(sample_number)
    if not a or not b:
        return 0.0
    m = difflib.SequenceMatcher(None, a, b)
    return sum(x.size for x in m.get_matching_blocks()) / len(b)


def tesseract_line(img: np.ndarray) -> tuple[str, float]:
    ok, buf = cv2.imencode(".png", img)
    r = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "7", "-l", "eng", "tsv"],
                       input=buf.tobytes(), capture_output=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    words, confs = [], []
    for line in r.stdout.decode("utf-8", "ignore").splitlines()[1:]:
        x = line.split("\t")
        if len(x) == 12 and x[11].strip():
            words.append(x[11].strip())
            confs.append(float(x[10]))
    return " ".join(words), (float(np.mean(confs)) if confs else 0.0)


def in_band(y: float, h: float, H: int) -> bool:
    yc = (y + h / 2) / H
    return yc <= 0.18 or yc >= 0.70


def tesseract_words(img: np.ndarray) -> list[tuple[int, float, float, str]]:
    """Words of a stacked montage: (x, y-centre, confidence, text). Mode 4 = one column of lines."""
    ok, buf = cv2.imencode(".png", img)
    r = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "4", "-l", "eng", "tsv"],
                       input=buf.tobytes(), capture_output=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    out = []
    for line in r.stdout.decode("utf-8", "ignore").splitlines()[1:]:
        x = line.split("\t")
        if len(x) == 12 and x[11].strip() and float(x[10]) >= 0:
            out.append((int(x[6]), int(x[7]) + int(x[9]) / 2, float(x[10]), x[11].strip()))
    return out


def components(mask: np.ndarray, H: int, W: int):
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
    glyphs = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        fill = area / float(w * h)
        if (0.012 * H <= h <= 0.15 * H and w <= 4 * h and 0.10 <= fill <= 0.95 and h >= 5 and in_band(y, h, H)):
            glyphs.append((x, y, w, h))
    k = max(12, int(0.035 * W))
    horiz = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(horiz, connectivity=8)
    bars = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if h <= 0.045 * H and w >= 0.035 * W and area / float(w * h) >= 0.6 and in_band(y, h, H):
            bars.append((x, y, w, h))
    return glyphs, bars


def lines_morph(glyphs, H, W):
    """Group glyph boxes into text lines: draw the boxes, dilate horizontally (gap tolerance 5 % of the image
    height), take connected components; a line needs >= 2 glyphs whose heights agree (max/min <= 2.2)."""
    if not glyphs:
        return []
    m = np.zeros((H, W), np.uint8)
    for x, y, w, h in glyphs:
        m[y:y + h, x:x + w] = 255
    kw = max(5, int(0.05 * H))
    d = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1)))
    n, lab = cv2.connectedComponents(d, connectivity=8)
    groups = {}
    for g in glyphs:
        cx, cy = g[0] + g[2] // 2, g[1] + g[3] // 2
        groups.setdefault(int(lab[cy, cx]), []).append(g)
    lines = []
    for k, gs in groups.items():
        if k == 0 or len(gs) < 2:
            continue
        hs = sorted(q[3] for q in gs)
        med = hs[len(hs) // 2]
        gs = [q for q in gs if 0.45 * med <= q[3] <= 2.2 * med]
        if len(gs) < 2:
            continue
        x0 = min(q[0] for q in gs); y0 = min(q[1] for q in gs)
        x1 = max(q[0] + q[2] for q in gs); y1 = max(q[1] + q[3] for q in gs)
        hs = sorted(q[3] for q in gs)
        lines.append((x0, y0, x1 - x0, y1 - y0, len(gs), hs[len(hs) // 2], float(np.std(hs) / max(np.mean(hs), 1))))
    return lines


def chain_lines(glyphs):
    glyphs = sorted(glyphs, key=lambda g: g[0])
    used = [False] * len(glyphs)
    lines = []
    for i, g in enumerate(glyphs):
        if used[i]:
            continue
        line = [g]
        used[i] = True
        cur = g
        for j in range(i + 1, len(glyphs)):
            if used[j]:
                continue
            h2 = glyphs[j]
            ref_h = np.median([q[3] for q in line])
            gap = h2[0] - (cur[0] + cur[2])
            yc1, yc2 = np.mean([q[1] + q[3] / 2 for q in line]), h2[1] + h2[3] / 2
            if (0.6 <= h2[3] / ref_h <= 1.7 and abs(yc1 - yc2) <= 0.45 * ref_h and -0.3 * ref_h <= gap <= 1.3 * ref_h):
                line.append(h2)
                used[j] = True
                cur = h2
            elif gap > 1.3 * ref_h:
                # glyphs are sorted by x: later ones are farther away, but a glyph of another line may sit
                # in between, so keep scanning a little
                if h2[0] - (cur[0] + cur[2]) > 4 * ref_h:
                    break
        if len(line) >= 2:
            xs = [q[0] for q in line]; ys = [q[1] for q in line]
            xe = [q[0] + q[2] for q in line]; ye = [q[1] + q[3] for q in line]
            lines.append((min(xs), min(ys), max(xe) - min(xs), max(ye) - min(ys), len(line)))
    return lines


def classify_line(text: str, conf: float, n_glyphs: int, polarity: str, sample_number: str, geom_label: bool = False):
    idm = id_match(text, sample_number)
    is_scale = bool(SCALE_RE.search(" " + text.strip()) or SCALE_LOOSE.search(text))
    if idm >= 0.6 and len(alnum(text)) <= 2.5 * len(alnum(sample_number)) + 4:
        return "sample_id", idm
    if is_scale and len(alnum(text)) <= 10:
        return "scale_value", idm
    if polarity == "white" and n_glyphs >= 3 and conf >= 60 and re.search(r"[A-Za-z0-9]{3,}", text):
        return "other_text", idm
    if geom_label:
        return "label_geometry", idm
    return None, idm


def detect(args):
    path, image_id, sample_number = args
    cv2.setNumThreads(1)
    full = cv2.imread(path, cv2.IMREAD_COLOR)
    H0, W0 = full.shape[:2]
    s_det = min(1.0, 1600.0 / max(H0, W0))  # detection runs on a copy at most 1,600 px long
    img = full if s_det == 1.0 else cv2.resize(full, None, fx=s_det, fy=s_det, interpolation=cv2.INTER_AREA)
    H, W = img.shape[:2]
    mn = img.min(axis=2).astype(np.int16)
    mx = img.max(axis=2).astype(np.int16)
    chroma = mx - mn
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kk = max(9, int(0.12 * H)) | 1
    tophat = cv2.morphologyEx(grey, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
    strict = ((mn >= 225) & (chroma <= 30)).astype(np.uint8) * 255
    local = ((mn >= 150) & (chroma <= 45) & (tophat >= 40)).astype(np.uint8) * 255
    black = ((mx <= 30) & (chroma <= 20)).astype(np.uint8) * 255
    # pass order: strict white; then (only if the meteorite number was not found) local-contrast white; then black
    passes = [("white", "strict", strict), ("white", "local", local), ("black", "strict", black)]
    elements = []
    mask = np.zeros((H, W), np.uint8)
    for polarity, mode, m in passes:
        if mode != "strict" or polarity == "black":
            if any(e["kind"] == "sample_id" for e in elements):
                break
        glyphs, _ = components(m, H, W)
        cands = []
        for (x, y, w, h, ng, gh, hcv) in lines_morph(glyphs, H, W):
            if w < 1.2 * h or h > 2.5 * gh or mask[y:y + h, x:x + w].mean() > 200:
                continue
            pad = max(2, int(0.25 * gh))
            x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
            yc = (y + h / 2) / H
            geom = (polarity == "white" and ng >= 4 and 0.035 * H <= gh <= 0.13 * H and hcv <= 0.35
                    and h <= 1.6 * gh and (yc >= 0.80 or yc <= 0.12))
            cands.append((x0, y0, x1, y1, gh, ng, geom))
        if not cands:
            continue
        # one Tesseract call per pass: stack the line crops (64 px text height) with white gaps and map the
        # recognised words back to their slot by vertical position
        crops, slots, ycur = [], [], 0
        for (x0, y0, x1, y1, h, ng, _) in cands:
            sc = 64.0 / max(h, 1)
            c = cv2.resize(255 - m[y0:y1, x0:x1], None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
            c = cv2.copyMakeBorder(c, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
            crops.append(c)
            slots.append((ycur, ycur + c.shape[0]))
            ycur += c.shape[0]
        Wm = max(c.shape[1] for c in crops)
        montage = np.vstack([cv2.copyMakeBorder(c, 0, 0, 0, Wm - c.shape[1], cv2.BORDER_CONSTANT, value=255) for c in crops])
        words = tesseract_words(montage)
        for k, ((x0, y0, x1, y1, h, ng, geom), (s0, s1)) in enumerate(zip(cands, slots)):
            ws = [w for w in words if s0 <= w[1] < s1]
            ws.sort(key=lambda w: w[0])
            text = " ".join(w[3] for w in ws)
            conf = float(np.mean([w[2] for w in ws])) if ws else 0.0
            kind, idm = classify_line(text, conf, ng, polarity, sample_number, geom)
            elements.append({"image_id": image_id, "polarity": polarity, "mode": mode, "type": "text_line",
                             "kind": kind or "rejected", "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
                             "n_glyphs": ng, "ocr": text, "ocr_conf": round(conf, 1), "id_match": round(idm, 2)})
            if kind:
                mask[y0:y1, x0:x1] = 255
    # scale bars: long horizontal strokes of either white candidate mask, kept only if they look like an overlay
    _, bars = components(strict | local, H, W)
    _, bars_black = components(black, H, W)
    for polarity, blist in (("white", bars), ("black", bars_black)):
        for (x, y, w, h) in blist:
            near_scale = any(e["kind"] == "scale_value" and abs((e["y"] + e["h"] / 2) - (y + h / 2)) <= 3 * max(h, e["h"])
                             and abs((e["x"] + e["w"] / 2) - (x + w / 2)) <= 0.25 * W for e in elements)
            yc = (y + h / 2) / H
            zone = yc >= 0.80 or yc <= 0.12
            ok = False
            if polarity == "white" and zone and w >= 0.06 * W and h <= 0.035 * H:
                fill_ok = (strict[y:y + h, x:x + w] > 0).mean() >= 0.85 or (near_scale and (local[y:y + h, x:x + w] > 0).mean() >= 0.85)
                above = grey[max(0, y - 2 * h - 2):max(0, y - 2), x:x + w]
                below = grey[min(H, y + h + 2):min(H, y + 3 * h + 2), x:x + w]
                bar_v = float(grey[y:y + h, x:x + w].mean())
                ctx = [float(a.mean()) for a in (above, below) if a.size]
                contrast_ok = bool(ctx) and min(bar_v - c for c in ctx) >= 30
                ok = fill_ok and (contrast_ok or near_scale)
            elif polarity == "black":
                ok = near_scale
            pad = max(2, int(0.5 * h))
            x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
            elements.append({"image_id": image_id, "polarity": polarity, "mode": "bar", "type": "bar",
                             "kind": "scale_bar" if ok else "rejected", "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
                             "n_glyphs": 0, "ocr": "", "ocr_conf": 0.0, "id_match": 0.0, "_near": near_scale})
    # keep at most the two longest bars per image, plus any bar next to a recognised scale value
    bars_ok = sorted([e for e in elements if e["type"] == "bar" and e["kind"] == "scale_bar"], key=lambda e: -e["w"])
    for k, e in enumerate(bars_ok):
        if k >= 2 and not e["_near"]:
            e["kind"] = "rejected"
    for e in elements:
        e.pop("_near", None)
        if e["type"] == "bar" and e["kind"] == "scale_bar":
            mask[e["y"]:e["y"] + e["h"], e["x"]:e["x"] + e["w"]] = 255
    if s_det != 1.0:  # boxes back to the original resolution
        for e in elements:
            x1, y1 = int(np.ceil((e["x"] + e["w"]) / s_det)), int(np.ceil((e["y"] + e["h"]) / s_det))
            e["x"], e["y"] = int(e["x"] / s_det), int(e["y"] / s_det)
            e["w"], e["h"] = min(W0, x1) - e["x"], min(H0, y1) - e["y"]
        mask = np.zeros((H0, W0), np.uint8)
        for e in elements:
            if e["kind"] != "rejected":
                mask[e["y"]:e["y"] + e["h"], e["x"]:e["x"] + e["w"]] = 255
    return image_id, H0, W0, mask, elements


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-table", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out_dir)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(a.image_table, dtype=str, keep_default_na=False)
    if a.limit:
        t = t.sample(a.limit, random_state=a.seed)
    jobs = [(str(Path(a.images_dir) / i), i, s) for i, s in zip(t.image_id, t.sample_number)]
    rows, els = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for image_id, H, W, mask, elements in ex.map(detect, jobs, chunksize=4):
            cv2.imwrite(str(out / "masks" / (Path(image_id).stem + ".png")), mask)
            acc = [e for e in elements if e["kind"] != "rejected"]
            rows.append({"image_id": image_id, "height": H, "width": W,
                         "mask_fraction": round(float((mask > 0).mean()), 5),
                         "has_sample_id": any(e["kind"] == "sample_id" for e in acc),
                         "has_scale_value": any(e["kind"] == "scale_value" for e in acc),
                         "has_scale_bar": any(e["kind"] == "scale_bar" for e in acc),
                         "has_other_text": any(e["kind"] == "other_text" for e in acc),
                         "n_elements": len(acc)})
            els.extend(elements)
    R = pd.DataFrame(rows).merge(t[["image_id", "meteorite_id", "sample_number", "illumination", "coarse_label", "fine_label"]], on="image_id")
    R.to_csv(out / "annotation_summary.csv", index=False)
    pd.DataFrame(els).to_csv(out / "annotation_elements.csv", index=False)
    print(f"images: {len(R)}")
    for c in ["has_sample_id", "has_scale_value", "has_scale_bar", "has_other_text"]:
        print(f"  {c:16s} {R[c].mean():.3f}")
    print("  any annotation  ", f"{(R.n_elements > 0).mean():.3f}")
    print("  mask fraction: mean", round(R.mask_fraction.mean(), 4), "median", round(R.mask_fraction.median(), 4))
    print(R.groupby("illumination")[["has_sample_id", "has_scale_bar", "mask_fraction"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
