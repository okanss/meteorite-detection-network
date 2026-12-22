#!/usr/bin/env python3
"""v9: corrected annotation masks for all 7,555 images (stored separately; the v7 masks are never changed).

Why: the AI-assisted audit pass (Annotation_Audit_Results_AI.csv, 250 images) and the v7 report found overlays that the v7 masks
leave visible: the blue 200-um bar and its '200um' value box on the whole-section scans, scan labels outside the v7 search bands or
cut short, white meteorite numbers with a dark outline or shadow on bright backgrounds, label boxes that stop one or two characters
early, scale values that sit above or below a bar that was masked, and long thin or black scale bars.

Rule: corrected mask = v7 mask UNION added boxes. No v7 box is removed (so a corrected mask never shows more of an overlay than the
v7 mask did). Same fill as v7 when used in experiments (constant median colour of the unmasked pixels, no inpainting); this script
writes masks only.

Added boxes, in order (each recorded with its reason in Corrected_Mask_Additions.csv):
  A blue_bar          whole-section scans: the pure-blue I-shaped 200-um bar (detector of v7 09a_blue_bars.py), padded by 30 % of
                      its height.
  B blue_value        the white '200um' value box next to the blue bar. Calibrated on 25 XPL scans: the box is centred on the bar,
                      about 7.5 x 2.7 bar heights, directly above or below it (gap about 1.2 bar heights). The side is chosen by the
                      number of dark text pixels; both sides are masked when the evidence is ambiguous.
  C scan_label        images wider than 1,000 px: Tesseract (page mode 11, full resolution) on the top 40 % of the image; words on
                      one line whose characters match the image's own meteorite number (>= 60 % of its characters, in order) are
                      boxed and padded by 50 % of the text height (covers the white label box and its edge line).
  D scan_repad        whole-section scans: v7 text boxes re-padded by 40 % of their height (v7 boxes leave the label-box edge).
  E scale_value_link  a v7 text line that v7 rejected but that lies directly above or below an accepted scale bar (horizontal
                      centre within the bar's extent, vertical gap <= 1.5 x line height), or whose OCR text is a unit ('mm', 'um').
  F scale_line        thin horizontal white or black lines (line response >= 25 grey levels against the rows 3 px above and below,
                      horizontal opening of 4 % of the width, height <= 2 % of the image + 3 px, length >= 5 % of the width) inside
                      a window around every scale element (bar or value): finds long thin bars, black bars and uncovered bar ends.
  G outlined_id       images whose number v7 did not confirm by OCR (routes label geometry, batch template, not flagged): white
                      glyphs enclosed by a dark outline or shadow (white = min(RGB) >= 170, chroma <= 50; >= 45 % of the ring
                      around the glyph at least 70 grey levels darker than its fill), in the top 30 % or bottom 38 % of the image,
                      grouped into lines of >= 3 glyphs; a line is accepted when Tesseract reads >= 50 % of the meteorite number
                      from the glyph-fill binarisation (or the grey crop); scale values are accepted next to a bar.
  H id_extend         every meteorite-number box (v7 or added) is extended left and right along its text row while columns contain
                      overlay-coloured pixels covering 10-85 % of the row band (gap tolerance 0.9 x text height, at most 1.2 x
                      the box width on each side). Fixes boxes that stop after 'MI', before '10A' or ',3'.
  I relaxed_template  images that still have no meteorite-number box by any route: the batch's typical full number box (J) if the
                      batch has one; otherwise, if the imaging batch (size + naming style, as v7 03b) has >= 8 detected numbers,
                      >= 80 % of them in the same half of the image, the box spanning the 10th-90th percentiles of their relative
                      coordinates (enlarged by 10 %) if it covers <= 10 % of the image. (v7 needed an interquartile range <= 0.04.)
  J id_batch_extend   number boxes completed to the batch's typical full label: start = median relative x0 and width = 75th
                      percentile of the boxes that OCR read in full (id match >= 0.9) in that batch (>= 5 such boxes).
  K value_batch_zone  a bar with no value box at the batch's usual bar-to-value offset (>= 5 consistent pairs) gets that zone.
  L value_band        the side of each bar where its value sits (from a value box or the batch geometry), across the bar's width
                      and 1.1 x the value height, added only where unmasked glyph-sized overlay components remain in that band.
  H is applied to scale values too, with a gap tolerance of 1.3 x text height (e.g. the '1' of '1 mm'). L needs >= 2 unmasked
                      glyph-sized overlay components on one row inside the band. J only extends boxes that start > 2 % of the
                      width after the batch's typical start or end before 85 % of its median full-label width (median = target).

    python3 v9_06_mask_corrections.py --images <folder of the extracted zip> [--workers 8]
Writes v9/Annotation_Validation/Corrected_Annotation_Masks/{masks/*.png, Corrected_Mask_Manifest.csv,
Corrected_Mask_Additions.csv, Corrected_Mask_Summary.json}.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V9 = HERE.parents[1]
PROJ = V9.parent
V7 = PROJ / "v7"
V7M = V7 / "Experiments/annotation_masks_final"
OUT = V9 / "Annotation_Validation/Corrected_Annotation_Masks"
UNIT_RE = re.compile(r"(\d|[Il|]|^)\s*(mm|um|µm|μm)\b", re.I)
CFG: dict = {}


# ------------------------------------------------------------------------------------------------------------- helpers
def alnum(s: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", str(s).upper())


def id_match(text: str, number: str) -> float:
    a, b = alnum(text), alnum(number)
    if not a or not b:
        return 0.0
    return sum(x.size for x in difflib.SequenceMatcher(None, a, b).get_matching_blocks()) / len(b)


def tesseract(img: np.ndarray, psm: int, tsv: bool):
    ok, buf = cv2.imencode(".png", img)
    args = ["tesseract", "stdin", "stdout", "--psm", str(psm), "-l", "eng"] + (["tsv"] if tsv else [])
    r = subprocess.run(args, input=buf.tobytes(), capture_output=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    txt = r.stdout.decode("utf-8", "ignore")
    if not tsv:
        return txt.strip()
    out = []
    for line in txt.splitlines()[1:]:
        x = line.split("\t")
        if len(x) == 12 and x[11].strip() and float(x[10]) >= 0:
            out.append((int(x[6]), int(x[7]), int(x[8]), int(x[9]), float(x[10]), x[11].strip()))
    return out


def clip_box(x0, y0, x1, y1, W, H):
    return max(0, int(x0)), max(0, int(y0)), min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1)))


def blue_bar(im):
    """v7 09a_blue_bars.blue_bar: the I-beam in pure blue (wide, low, with a bar through the middle)."""
    b, g, r = (im[..., k].astype(np.int16) for k in range(3))
    m = ((b > 170) & (g < 90) & (r < 90)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    best = None
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if 30 <= w <= 400 and 8 <= h <= w and area >= 3 * w:
            if m[y + h // 2, x:x + w].mean() > .9 and (best is None or area > best[4]):
                best = (int(x), int(y), int(w), int(h), int(area))
    return best


# ------------------------------------------------------------------------------------------------------------- detectors
def scan_blue(im, add):
    H, W = im.shape[:2]
    bb = blue_bar(im)
    if not bb:
        return False
    x, y, w, h, _ = bb
    p = 0.3 * h
    add("blue_bar", clip_box(x - p, y - p, x + w + p, y + h + p, W, H))
    cx, bw, bh, gap = x + w / 2, 8.5 * h, 3.0 * h, 1.4 * h
    above = clip_box(cx - bw / 2, y - gap - bh, cx + bw / 2, y, W, H)
    below = clip_box(cx - bw / 2, y + h, cx + bw / 2, y + h + gap + bh, W, H)
    dark = []
    for (x0, y0, x1, y1) in (above, below):
        c = im[y0:y1, x0:x1]
        dark.append(int(((c.max(axis=2) <= 110)).sum()) if c.size else 0)
    if max(dark) >= 3 * max(1, min(dark)) and max(dark) >= 40:
        add("blue_value", above if dark[0] > dark[1] else below)
    else:
        add("blue_value", above)
        add("blue_value", below)
    return True


def word_lines(words, number, min_match=0.6):
    """Group Tesseract words into lines and return boxes of lines that match the meteorite number."""
    words = [w for w in words if w[4] >= 40 and re.search(r"[A-Za-z0-9]", w[5])]
    words.sort(key=lambda w: (w[1] + w[3] / 2, w[0]))
    lines = []
    for w in words:
        for L in lines:
            ref = L[-1]
            if abs((w[1] + w[3] / 2) - (ref[1] + ref[3] / 2)) <= 0.5 * max(ref[3], w[3]):
                L.append(w)
                break
        else:
            lines.append([w])
    out = []
    for L in lines:
        L.sort(key=lambda w: w[0])
        # contiguous runs (gap <= 1.5 x height)
        run = [L[0]]
        runs = []
        for w in L[1:]:
            if w[0] - (run[-1][0] + run[-1][2]) <= 1.5 * max(w[3], run[-1][3]):
                run.append(w)
            else:
                runs.append(run)
                run = [w]
        runs.append(run)
        for run in runs:
            txt = " ".join(w[5] for w in run)
            if id_match(txt, number) >= min_match and len(alnum(txt)) <= 2.5 * len(alnum(number)) + 6:
                x0 = min(w[0] for w in run); y0 = min(w[1] for w in run)
                x1 = max(w[0] + w[2] for w in run); y1 = max(w[1] + w[3] for w in run)
                out.append((x0, y0, x1, y1, txt))
    return out


def scan_label(im, number, add):
    H, W = im.shape[:2]
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    band = g[: int(0.40 * H)]
    found = False
    for src in (band, 255 - band):
        for (x0, y0, x1, y1, txt) in word_lines(tesseract(src, 11, True), number):
            h = y1 - y0
            add("scan_label", clip_box(x0 - 0.5 * h, y0 - 0.5 * h, x1 + 0.5 * h, y1 + 0.5 * h, W, H), txt)
            found = True
        if found:
            break
    return found


def overlay_maps(im):
    mn = im.min(axis=2).astype(np.int16)
    mx = im.max(axis=2).astype(np.int16)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    H = im.shape[0]
    kk = max(9, int(0.12 * H)) | 1
    tophat = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
    strict = (mn >= 225) & (mx - mn <= 30)
    local = (mn >= 150) & (mx - mn <= 45) & (tophat >= 40)
    black = (mx <= 30) & (mx - mn <= 20)
    return g, strict, local, black


def outlined_glyphs(im, g):
    """White glyph fills enclosed by a dark outline or shadow."""
    H, W = im.shape[:2]
    mn = im.min(axis=2).astype(np.int16)
    mx = im.max(axis=2).astype(np.int16)
    wm = ((mn >= 170) & (mx - mn <= 50)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(wm, 8)
    gi = g.astype(np.int16)
    out = []
    k5 = np.ones((5, 5), np.uint8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        yc = (y + h / 2) / H
        if not (yc <= 0.30 or yc >= 0.62):
            continue
        if not (0.025 * H <= h <= 0.14 * H and w <= 1.6 * h and a / float(w * h) >= 0.12 and h >= 6):
            continue
        x0, y0 = max(0, x - 3), max(0, y - 3)
        x1, y1 = min(W, x + w + 3), min(H, y + h + 3)
        sub = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        ring = cv2.dilate(sub, k5) - sub
        if ring.sum() == 0:
            continue
        fill = gi[y0:y1, x0:x1][sub > 0].mean()
        if (gi[y0:y1, x0:x1][ring > 0] <= fill - 70).mean() >= 0.45:
            out.append((int(x), int(y), int(w), int(h), i))
    return out, lab


def group_lines(gl):
    gl = sorted(gl, key=lambda q: q[0])
    used = [False] * len(gl)
    lines = []
    for i, g0 in enumerate(gl):
        if used[i]:
            continue
        cur = [g0]
        used[i] = True
        for j in range(i + 1, len(gl)):
            if used[j]:
                continue
            q = gl[j]
            mh = float(np.median([c[3] for c in cur]))
            gap = q[0] - (cur[-1][0] + cur[-1][2])
            yc = np.mean([c[1] + c[3] / 2 for c in cur])
            if 0.6 <= q[3] / mh <= 1.6 and abs(q[1] + q[3] / 2 - yc) <= 0.4 * mh and -0.3 * mh <= gap <= 1.6 * mh:
                cur.append(q)
                used[j] = True
            elif gap > 4 * mh:
                break
        if len(cur) >= 3:
            lines.append(cur)
    return lines


def outlined_ids(im, g, number, bars, add):
    H, W = im.shape[:2]
    gl, lab = outlined_glyphs(im, g)
    fills = np.zeros((H, W), bool)
    found = False
    for L in group_lines(gl):
        x0 = min(q[0] for q in L); y0 = min(q[1] for q in L)
        x1 = max(q[0] + q[2] for q in L); y1 = max(q[1] + q[3] for q in L)
        h = y1 - y0
        p = max(2, int(0.3 * h))
        X0, Y0, X1, Y1 = clip_box(x0 - p, y0 - p, x1 + p, y1 + p, W, H)
        ids = [q[4] for q in L]
        fm = np.isin(lab[Y0:Y1, X0:X1], ids)
        sc = 64.0 / max(h, 1)
        b = cv2.resize(np.where(fm, 0, 255).astype(np.uint8), None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
        b = cv2.copyMakeBorder(b, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        c = cv2.resize(g[Y0:Y1, X0:X1], None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        texts = [tesseract(b, 7, False), tesseract(c, 7, False)]
        best = max(texts, key=lambda t: id_match(t, number))
        near_bar = any(abs((x0 + x1) / 2 - (bx0 + bx1) / 2) <= 0.6 * (bx1 - bx0) and min(abs(y1 - by0), abs(by1 - y0)) <= 1.5 * h
                       for (bx0, by0, bx1, by1) in bars)
        pad = max(2, int(0.25 * h))
        box = clip_box(x0 - pad, y0 - pad, x1 + pad, y1 + pad, W, H)
        if id_match(best, number) >= 0.5 and len(alnum(best)) >= 3 and (x1 - x0) <= 0.45 * W and len(L) <= 2 * len(alnum(number)) + 2:
            add("outlined_id", box, best)
            fills[Y0:Y1, X0:X1] |= fm
            found = True
        elif near_bar and any(UNIT_RE.search(t) for t in texts):
            add("outlined_scale_value", box, " | ".join(texts))
            fills[Y0:Y1, X0:X1] |= fm
    return found, fills


def scale_lines(im, g, elems, add, W, H):
    """Thin horizontal white/black lines near scale elements (bars or values)."""
    gi = g.astype(np.int16)
    up = np.roll(gi, 3, axis=0)
    dn = np.roll(gi, -3, axis=0)
    resp_w = gi - np.maximum(up, dn)
    resp_b = np.minimum(up, dn) - gi
    k = max(9, int(0.04 * W))
    for (x0, y0, x1, y1) in elems:
        h = max(4, y1 - y0)
        cx = (x0 + x1) / 2
        X0, Y0, X1, Y1 = clip_box(cx - 0.35 * W, y0 - 1.5 * h, cx + 0.35 * W, y1 + 1.5 * h, W, H)
        if X1 - X0 < k or Y1 - Y0 < 7:
            continue
        for resp in (resp_w, resp_b):
            L = (resp[Y0:Y1, X0:X1] >= 25).astype(np.uint8)
            L[:3] = 0
            L[-3:] = 0
            L = cv2.morphologyEx(L, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
            n, lab, st, _ = cv2.connectedComponentsWithStats(L, 8)
            white = resp is resp_w
            for i in range(1, n):
                x, y, w, hh, a = st[i]
                gx0, gx1 = X0 + x, X0 + x + w
                if not (hh <= 0.02 * H + 3 and w >= 0.05 * W and gx0 <= x1 and gx1 >= x0):
                    continue
                px = im[Y0:Y1, X0:X1][lab == i]
                if (white and px.min(axis=1).mean() >= 190) or (not white and px.max(axis=1).mean() <= 70):
                    add("scale_line", clip_box(gx0 - 2, Y0 + y - 2, gx1 + 2, Y0 + y + hh + 2, W, H))


def complete_cut(box, cand, W, H):
    """Glyph-sized overlay components that cross the edge of a box (partly inside) are added to it."""
    x0, y0, x1, y1 = (int(v) for v in box)
    ht = max(4.0, (y1 - y0) / 1.5)
    X0, Y0, X1, Y1 = clip_box(x0 - ht, y0 - 0.9 * ht, x1 + ht, y1 + 0.9 * ht, W, H)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand[Y0:Y1, X0:X1].astype(np.uint8), 8)
    nx0, ny0, nx1, ny1 = x0, y0, x1, y1
    for i in range(1, n):
        x, y, w, h, a = st[i]
        gx0, gy0, gx1, gy1 = X0 + x, Y0 + y, X0 + x + w, Y0 + y + h
        inside = min(gx1, x1) > max(gx0, x0) and min(gy1, y1) > max(gy0, y0)
        crosses = gx0 < x0 or gy0 < y0 or gx1 > x1 or gy1 > y1
        if inside and crosses and 0.3 * ht <= h <= 1.5 * ht and w <= 3 * ht and a >= 0.08 * w * h:
            nx0, ny0, nx1, ny1 = min(nx0, gx0 - 2), min(ny0, gy0 - 2), max(nx1, gx1 + 2), max(ny1, gy1 + 2)
    return clip_box(nx0, ny0, nx1, ny1, W, H)


def extend_id(box, cand, W, H, tol=0.8):
    """Extend a number box along its text row with glyph-sized components of overlay-coloured pixels (chained, gap <= 0.8 x
    text height, at most 3 text heights beyond the box on each side)."""
    x0, y0, x1, y1 = (int(v) for v in box)
    ht = max(4.0, (y1 - y0) / 1.5)  # boxes carry a 25 % pad above and below the text
    yc = (y0 + y1) / 2
    X0, Y0, X1, Y1 = clip_box(x0 - 3 * ht, yc - 0.85 * ht, x1 + 3 * ht, yc + 0.85 * ht, W, H)
    sub = cand[Y0:Y1, X0:X1].astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(sub, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        cy = Y0 + y + h / 2
        if 0.45 * ht <= h <= 1.3 * ht and w <= 3 * ht and abs(cy - yc) <= 0.35 * ht and a >= 0.08 * w * h:
            comps.append((X0 + x, Y0 + y, X0 + x + w, Y0 + y + h))
    nx0, nx1 = x0, x1
    changed = True
    while changed:
        changed = False
        for (cx0, cy0, cx1, cy1) in comps:
            if cx1 <= nx0 and nx0 - cx1 <= tol * ht and cx0 < nx0:
                nx0, changed = cx0, True
            elif cx0 >= nx1 and cx0 - nx1 <= tol * ht and cx1 > nx1:
                nx1, changed = cx1, True
    if (nx0, nx1) == (x0, x1):
        return (x0, y0, x1, y1)
    pad = max(2, int(0.2 * ht))
    return clip_box(nx0 - (pad if nx0 < x0 else 0), y0, nx1 + (pad if nx1 > x1 else 0), y1, W, H)


def batch_stats(E: pd.DataFrame, d: pd.DataFrame):
    """Per imaging batch (v7 03b definition), learned from the batch's own v7 detections:
    id_typ  : typical start (median relative x0) and full width (75th percentile of relative widths) of meteorite-number boxes
              that OCR read in full (id_match >= 0.9), with their vertical centre; needs >= 5 such boxes.
    val_typ : position of the scale value relative to its bar (median offset of the value centre from the bar centre, in
              image fractions) and the value's median size; needs >= 5 images with one value overlapping a bar horizontally and a
              consistent vertical offset (interquartile range <= 0.03 of the height)."""
    dims = d.set_index("image_id")[["width", "height", "batch"]]
    e = E[E.kind != "rejected"].join(dims, on="image_id")
    e = e[e.batch.notna()]
    e["rx0"], e["rw"] = e.x / e.width, e.w / e.width
    e["rcy"], e["rh"] = (e.y + e.h / 2) / e.height, e.h / e.height
    e["rcx"] = (e.x + e.w / 2) / e.width
    full = e[(e.kind == "sample_id") & (e.polarity != "template") & (e.id_match.astype(float) >= 0.9)]
    id_typ = {}
    for b, g in full.groupby("batch"):
        if len(g) >= 5:
            id_typ[b] = (float(g.rx0.median()), float(g.rw.median()), float(g.rcy.median()), float(g.rh.median()), len(g))
    val_typ = {}
    vals = e[(e.kind == "scale_value") & (e.polarity != "template")]
    bars = e[(e.kind == "scale_bar") & (e.polarity != "template")]
    pairs = []
    for iid, v in vals.groupby("image_id"):
        if len(v) != 1:
            continue
        v = v.iloc[0]
        bb = bars[bars.image_id == iid]
        bb = bb[(bb.x <= v.x + v.w) & (bb.x + bb.w >= v.x)]
        if len(bb) == 0:
            continue
        b0 = bb.iloc[(bb.rcy - v.rcy).abs().argsort().iloc[0]]
        pairs.append({"batch": v.batch, "dx": v.rcx - b0.rcx, "dy": v.rcy - b0.rcy, "rw": v.rw, "rh": v.rh})
    P = pd.DataFrame(pairs)
    if len(P):
        for b, g in P.groupby("batch"):
            if len(g) >= 5 and (g.dy.quantile(0.75) - g.dy.quantile(0.25)) <= 0.03:
                val_typ[b] = (float(g.dx.median()), float(g.dy.median()), float(g.rw.quantile(0.75)), float(g.rh.quantile(0.75)), len(g))
    return id_typ, val_typ


# ------------------------------------------------------------------------------------------------------------- per image
def work(args):
    image_id, number, route, acq, batch, els = args
    cv2.setNumThreads(1)
    im = cv2.imread(str(Path(CFG["images"]) / image_id), cv2.IMREAD_COLOR)
    H, W = im.shape[:2]
    m7 = cv2.imread(str(V7M / "masks" / (Path(image_id).stem + ".png")), cv2.IMREAD_GRAYSCALE)
    adds = []

    def add(reason, box, text=""):
        x0, y0, x1, y1 = box
        if x1 > x0 and y1 > y0:
            adds.append({"image_id": image_id, "reason": reason, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "text": str(text)[:60]})

    acc = [e for e in els if e["kind"] != "rejected"]
    rej = [e for e in els if e["kind"] == "rejected" and e["type"] == "text_line"]
    bars = [(e["x"], e["y"], e["x"] + e["w"], e["y"] + e["h"]) for e in acc if e["kind"] == "scale_bar"]
    vals = [(e["x"], e["y"], e["x"] + e["w"], e["y"] + e["h"]) for e in acc if e["kind"] == "scale_value"]
    idbox = [(e["x"], e["y"], e["x"] + e["w"], e["y"] + e["h"]) for e in acc if e["kind"] in ("sample_id", "label_geometry")]
    scan = acq == "whole-section scan"
    # A/B blue bar and value box; C scan label OCR; D re-pad v7 text boxes on scans
    if W > 1000:
        scan_blue(im, add)
        scan_label(im, number, add)
    if scan:
        for e in acc:
            if e["type"] in ("text_line", "template") and e["kind"] in ("sample_id", "label_geometry", "scale_value", "other_text"):
                p = 0.4 * e["h"]
                add("scan_repad", clip_box(e["x"] - p, e["y"] - p, e["x"] + e["w"] + p, e["y"] + e["h"] + p, W, H))
    # E scale values next to bars (lines v7 rejected) or reading as a unit
    for e in rej:
        ex0, ey0, ex1, ey1 = e["x"], e["y"], e["x"] + e["w"], e["y"] + e["h"]
        cx = (ex0 + ex1) / 2
        link = any(bx0 - 0.1 * (bx1 - bx0) <= cx <= bx1 + 0.1 * (bx1 - bx0) and
                   max(0, max(by0, ey0) - min(by1, ey1)) <= 1.5 * e["h"] for (bx0, by0, bx1, by1) in bars)
        yc = (ey0 + ey1) / 2 / H
        unit = bool(UNIT_RE.search(str(e["ocr"]))) and len(alnum(e["ocr"])) <= 8 and (yc >= 0.7 or yc <= 0.2)
        if (link and e["h"] <= 0.15 * H and e["w"] <= 0.45 * W) or unit:
            add("scale_value_link", (ex0, ey0, ex1, ey1), e["ocr"])
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    # G outlined white numbers (only where v7 did not confirm the number by OCR)
    fills = np.zeros((H, W), bool)
    if route != "OCR match" and not scan:
        s = min(1.0, 1600.0 / max(H, W))
        if s < 1:
            ims = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            gs = cv2.cvtColor(ims, cv2.COLOR_BGR2GRAY)
            tmp = []
            outlined_ids(ims, gs, number, [tuple(int(v * s) for v in b) for b in bars + vals],
                         lambda r, b, t="": tmp.append((r, b, t)))
            for r_, b_, t_ in tmp:
                add(r_, clip_box(b_[0] / s, b_[1] / s, b_[2] / s, b_[3] / s, W, H), t_)
        else:
            _, fills = outlined_ids(im, g, number, bars + vals, add)
    # F thin scale lines near scale elements (v7 bars/values and added values)
    sc_el = bars + vals + [(a["x0"], a["y0"], a["x1"], a["y1"]) for a in adds if a["reason"] in ("scale_value_link", "outlined_scale_value")]
    if not scan:
        scale_lines(im, g, sc_el, add, W, H)
    # H extend meteorite-number and scale-value boxes along their row (glyph-sized overlay components)
    if not scan:
        _, strict, local, black = overlay_maps(im)
        cand = strict | local | fills | black
    all_ids = idbox + [(e["x"], e["y"], e["x"] + e["w"], e["y"] + e["h"]) for e in acc if e["kind"] == "sample_id" and e["type"] == "template"] \
        + [(a["x0"], a["y0"], a["x1"], a["y1"]) for a in adds if a["reason"] in ("outlined_id",)]
    all_vals = vals + [(a["x0"], a["y0"], a["x1"], a["y1"]) for a in adds if a["reason"] in ("scale_value_link", "outlined_scale_value")]
    if not scan:
        for b in all_ids:
            nb = extend_id(b, cand, W, H)
            if nb != tuple(int(v) for v in b):
                add("id_extend", nb)
        for b in all_vals:
            nb = extend_id(b, cand, W, H, tol=1.3)
            if nb != tuple(int(v) for v in b):
                add("value_extend", nb)
        # L value band: the side of each bar where its value sits (from a value box or the batch geometry), over the bar's width
        vt0 = CFG["val_typ"].get(batch)
        cur = m7 > 0
        for a_ in adds:
            cur[a_["y0"]:a_["y1"], a_["x0"]:a_["x1"]] = True

        def residual_text(box, vh):
            X0, Y0, X1, Y1 = box
            r = (cand[Y0:Y1, X0:X1] & ~cur[Y0:Y1, X0:X1]).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(r, 8)
            gl = [st[i] for i in range(1, n) if 0.55 * vh / 1.5 <= st[i][3] <= 1.3 * vh / 1.5 * 1.5 and st[i][2] <= 1.5 * vh
                  and st[i][4] >= 0.15 * st[i][2] * st[i][3]]
            cys = sorted(q[1] + q[3] / 2 for q in gl)
            return any(abs(cys[k + 1] - cys[k]) <= 0.25 * vh for k in range(len(cys) - 1))
        for (bx0, by0, bx1, by1) in bars:
            side, vh = None, None
            for (vx0, vy0, vx1, vy1) in all_vals:
                if min(vx1, bx1) > max(vx0, bx0) and min(abs(vy1 - by0), abs(by1 - vy0)) <= 1.5 * (vy1 - vy0):
                    side, vh = ("above" if (vy0 + vy1) / 2 < (by0 + by1) / 2 else "below"), vy1 - vy0
                    break
            if side is None and vt0:
                side, vh = ("above" if vt0[1] < 0 else "below"), vt0[3] * H
            if side is None:
                continue
            bw = bx1 - bx0
            if side == "above":
                band = clip_box(bx0 - 0.05 * bw, by0 - 1.1 * vh, bx1 + 0.05 * bw, by0 + 1, W, H)
            else:
                band = clip_box(bx0 - 0.05 * bw, by1 - 1, bx1 + 0.05 * bw, by1 + 1.1 * vh, W, H)
            if residual_text(band, vh):  # only where unmasked glyph-sized overlay components remain
                add("value_band", band)
    # J complete number boxes to the batch's typical full label (start and width learned from full OCR reads in the batch)
    it = CFG["id_typ"].get(batch)
    if it and not scan:
        tx0, tw, tcy, th, _ = it
        for (x0, y0, x1, y1) in all_ids:
            if abs((y0 + y1) / 2 / H - tcy) <= max(0.05, th) and abs(x0 / W - tx0) <= 0.15 and (x0 > (tx0 + 0.02) * W or x1 < (tx0 + 0.85 * tw) * W):
                nx0 = min(x0, int(tx0 * W) - int(0.01 * W))
                nx1 = max(x1, nx0 + int(np.ceil(tw * W)) + int(0.01 * W))
                if nx0 < x0 or nx1 > x1:
                    add("id_batch_extend", clip_box(nx0, y0, nx1, y1, W, H))
    # K value zone next to a bar that has no value box, from the batch's own bar-value geometry
    vt = CFG["val_typ"].get(batch)
    if vt and not scan:
        dx, dy, rw, rh, _ = vt
        allv = all_vals + [(a["x0"], a["y0"], a["x1"], a["y1"]) for a in adds if a["reason"] == "value_extend"]
        for (bx0, by0, bx1, by1) in bars:
            bcx, bcy = (bx0 + bx1) / 2, (by0 + by1) / 2
            vcx, vcy = bcx + dx * W, bcy + dy * H
            zone = clip_box(vcx - 0.6 * rw * W, vcy - 0.6 * rh * H, vcx + 0.6 * rw * W, vcy + 0.6 * rh * H, W, H)
            covered = any(min(zone[2], v[2]) - max(zone[0], v[0]) > 0.3 * (zone[2] - zone[0]) and
                          min(zone[3], v[3]) - max(zone[1], v[1]) > 0.3 * (zone[3] - zone[1]) for v in allv)
            if not covered:
                add("value_batch_zone", zone)
    new = m7.copy()
    for a in adds:
        new[a["y0"]:a["y1"], a["x0"]:a["x1"]] = 255
    has_id = route != "not flagged" or any(a["reason"] in ("scan_label", "outlined_id") for a in adds)
    return image_id, W, H, adds, has_id, new


def init(cfg):
    CFG.update(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder with the extracted images")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=str, default="", help="comma-separated image ids (testing)")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    import importlib.util
    spec = importlib.util.spec_from_file_location("v905", HERE / "v9_05_mask_audit_sample.py")
    v905 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v905)
    M = pd.read_csv(V7 / "Split_Manifest.csv", keep_default_na=False)
    S = pd.read_csv(V7M / "annotation_summary_final.csv", keep_default_na=False)
    E = pd.read_csv(V7M / "annotation_elements.csv", keep_default_na=False)
    tb = lambda c: S[c].astype(str) == "True"
    geo = set(E.loc[E.kind == "label_geometry", "image_id"])
    S["route"] = np.select([tb("has_sample_id"), S.image_id.isin(geo), tb("fallback_sample_id")],
                           ["OCR match", "label geometry", "batch template"], "not flagged")
    d = M.merge(S[["image_id", "route", "batch"]], on="image_id")
    d["acq"] = np.where(d.image_id.str.contains("30X", case=False) & (d.width > 1000), "whole-section scan", "microscope field")
    if a.limit:
        d = d[d.image_id.isin(a.limit.split(","))]
    id_typ, val_typ = batch_stats(E, M.merge(S[["image_id", "batch"]], on="image_id"))
    print(f"batch statistics: number boxes for {len(id_typ)} batches, bar-value geometry for {len(val_typ)} batches", flush=True)
    by = {k: g.to_dict("records") for k, g in E.groupby("image_id")}
    jobs = [(r.image_id, r.sample_number, r.route, r.acq, r.batch, by.get(r.image_id, [])) for r in d.itertuples()]
    results = {}
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=({"images": a.images, "id_typ": id_typ, "val_typ": val_typ},)) as ex:
        for k, (image_id, W, H, adds, has_id, new) in enumerate(ex.map(work, jobs, chunksize=4)):
            results[image_id] = [W, H, adds, has_id, new]
            if k % 500 == 0:
                print(k, flush=True)
    # I relaxed batch templates for images still without a number box
    det = E[E.kind.isin(["sample_id", "label_geometry"]) & (E.polarity != "template")].merge(d[["image_id", "batch", "width", "height"]], on="image_id")
    addl = pd.DataFrame([x for v in results.values() for x in v[2] if x["reason"] in ("scan_label", "outlined_id")])
    if len(addl):
        addl = addl.merge(d[["image_id", "batch", "width", "height"]], on="image_id").rename(columns={"x0": "x", "y0": "y"})
        addl["w"], addl["h"] = addl.x1 - addl.x, addl.y1 - addl.y
        det = pd.concat([det[["image_id", "batch", "width", "height", "x", "y", "w", "h"]], addl[["image_id", "batch", "width", "height", "x", "y", "w", "h"]]])
    det = det.sort_values("x").drop_duplicates("image_id")
    det["rx0"], det["ry0"] = det.x / det.width, det.y / det.height
    det["rx1"], det["ry1"] = (det.x + det.w) / det.width, (det.y + det.h) / det.height
    templ = {}
    for b, g in det.groupby("batch"):
        if len(g) < 8:
            continue
        top = ((g.ry0 + g.ry1) / 2 < 0.5).mean()
        if 0.2 < top < 0.8:
            continue
        g = g[((g.ry0 + g.ry1) / 2 < 0.5) == (top >= 0.8)]
        x0, y0 = g.rx0.quantile(0.10), g.ry0.quantile(0.10)
        x1, y1 = g.rx1.quantile(0.90), g.ry1.quantile(0.90)
        w, h = x1 - x0, y1 - y0
        x0, y0, x1, y1 = max(0, x0 - 0.1 * w), max(0, y0 - 0.1 * h), min(1, x1 + 0.1 * w), min(1, y1 + 0.1 * h)
        if (x1 - x0) * (y1 - y0) <= 0.10:
            templ[b] = (x0, y0, x1, y1, len(g))
    bmap = dict(zip(d.image_id, d.batch))
    for b, (tx0, tw, tcy, th, nb) in id_typ.items():
        templ[b] = (max(0, tx0 - 0.01), max(0, tcy - 0.8 * th), min(1, tx0 + tw + 0.01), min(1, tcy + 0.8 * th), nb)
    for image_id, (W, H, adds, has_id, new) in results.items():
        if not has_id and bmap[image_id] in templ:
            t = templ[bmap[image_id]]
            box = clip_box(t[0] * W, t[1] * H, t[2] * W, t[3] * H, W, H)
            adds.append({"image_id": image_id, "reason": "relaxed_template", "x0": box[0], "y0": box[1], "x1": box[2], "y1": box[3],
                         "text": f"batch {bmap[image_id]} n={t[4]}"})
            new[box[1]:box[3], box[0]:box[2]] = 255
    rows, allad = [], []
    for image_id, (W, H, adds, has_id, new) in results.items():
        m7 = cv2.imread(str(V7M / "masks" / (Path(image_id).stem + ".png")), cv2.IMREAD_GRAYSCALE)
        p = out / "masks" / (Path(image_id).stem + ".png")
        cv2.imwrite(str(p), new)
        changed = bool((new != m7).any())
        reasons = sorted({x["reason"] for x in adds if (new[x["y0"]:x["y1"], x["x0"]:x["x1"]] > 0).any()}) if changed else []
        # reasons that actually changed pixels
        eff = []
        for rsn in sorted({x["reason"] for x in adds}):
            mm = m7.copy()
            for x in adds:
                if x["reason"] == rsn:
                    mm[x["y0"]:x["y1"], x["x0"]:x["x1"]] = 255
            if (mm != m7).any():
                eff.append(rsn)
        rows.append({"image_id": image_id, "changed": "yes" if changed else "no", "reason": ";".join(eff) if changed else "",
                     "old_mask_fraction": round(float((m7 > 0).mean()), 5), "new_mask_fraction": round(float((new > 0).mean()), 5),
                     "added_fraction": round(float(((new > 0) & (m7 == 0)).mean()), 5),
                     "width": W, "height": H, "v7_mask_sha256": hashlib.sha256(cv2.imencode(".png", m7)[1].tobytes()).hexdigest() if False else hashlib.sha256((V7M / "masks" / (Path(image_id).stem + ".png")).read_bytes()).hexdigest(),
                     "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "mask_file": f"masks/{p.name}"})
        allad.extend(adds)
    R = pd.DataFrame(rows).merge(d[["image_id", "route", "acq", "illumination"]], on="image_id").rename(columns={"route": "v7_id_route", "acq": "acquisition"})
    R = R.sort_values("image_id")
    R.to_csv(out / "Corrected_Mask_Manifest.csv", index=False)
    pd.DataFrame(allad).to_csv(out / "Corrected_Mask_Additions.csv", index=False)
    summ = {"images": int(len(R)), "changed": int((R.changed == "yes").sum()),
            "by_reason": {k: int(v) for k, v in pd.Series([x for s in R.reason for x in s.split(";") if x]).value_counts().items()},
            "relaxed_templates": len(templ),
            "mean_mask_fraction_v7": float(R.old_mask_fraction.mean()), "mean_mask_fraction_v9": float(R.new_mask_fraction.mean()),
            "changed_by_acquisition": {k: int(v) for k, v in R[R.changed == "yes"].acquisition.value_counts().items()}}
    (out / "Corrected_Mask_Summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
