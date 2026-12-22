#!/usr/bin/env python3
"""Masks for the 33 thin-section images classified after the March 2026 snapshot (v9/Independent_Evaluation/
new_records_images/), made with the same procedure as the corrected v9 masks of the 7,555 benchmark images:

  1. v7 detector (v7/Experiments/scripts/03_annotation_masks.detect: OCR of the image's own meteorite number, scale
     values, other text, label geometry, scale bars) and the v7 final bar rule (03b filter_bars), v7 batch templates where the
     image's batch or size has one (none of these sizes has a v7 template);
  2. v9 corrections (v9/Experiments/scripts/v9_06_mask_corrections.work: rules A-H, J-L; the batch rules J, K, L
     use the benchmark batches' statistics, which do not exist for these new naming styles, and the corpus-level relaxed
     template rule I is not applied).
  3. Two rules for this imaging style, set after looking at the first masks (all 33 images carry only a small white scale value
     such as "100 um" with a thin white bar under it, at the bottom right; no meteorite number is printed):
     N1 the blue-bar rules A/B are dropped (they are meant for the 30X whole-section scans; on these XPL images a blue mineral
        grain can match the blue I-bar shape);
     N2 scale overlay: Tesseract (page mode 11, both polarities, confidence >= 50) on the bottom-right region (x > 45 %,
        y > 70 % of the image); unit words ('um', 'µm', read also as 'pm'; confidence >= 25), numbers of 2-4 digits
        (confidence >= 50) with a unit word right beside them, and a confident '100' (>= 70; or '400') alone, widened to the
        right by 1.3 x its width for the unit, are boxed; thin white horizontal bars
        (min(RGB) >= 200, length 1.5-15 % of the width, height <= 1.2 % + 3 px): the bar closest below an accepted value word
        (gap <= 2.5 text heights) is joined to the word in one box (bar width + 10 % each side); boxes are padded by 35 % of the
        text height.
     N3 the final mask is the N2 box alone (the general v7/v9 boxes fell on minerals in this style); the v7-procedure scale
        elements in the bottom-right corner are used only where N2 finds no scale value.
     N4 where neither finds it, a style template box (x 50-99 %, y 78-99.5 % of the image; the range of the overlay positions
        found in the other images of this style).
     N5 every value box is extended down by 1.8 value heights and sideways by 25 % of its width (the bar sits under the value).
The modules are imported read-only; nothing in v7 or Experiments is written. No model is run on these images.

    python3 make_new_record_masks.py
Writes masks_new_records/<stem>.png (255 = fill) and New_Records_Mask_Manifest.csv beside this script.
"""
import hashlib
import importlib.util
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V9 = HERE.parents[1]
PROJ = V9.parent
IMG = V9 / "Independent_Evaluation/new_records_images"
OUT = HERE / "masks_new_records"


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


v703 = load("v703", PROJ / "v7/Experiments/scripts/03_annotation_masks.py")
v703b = load("v703b", PROJ / "v7/Experiments/scripts/03b_batch_template_fallback.py")
v906 = load("v906", V9 / "Experiments/scripts/v9_06_mask_corrections.py")


def scale_overlay(im):
    import re
    H, W = im.shape[:2]
    y0, x0 = int(0.70 * H), int(0.45 * W)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    reg = g[y0:, x0:]
    raw = []
    for src in (reg, 255 - reg):
        for w in v906.tesseract(src, 11, True):
            if w[4] >= 25:
                raw.append((w[0] + x0, w[1] + y0, w[0] + w[2] + x0, w[1] + w[3] + y0, w[5], w[4]))
    # Tesseract reads the micro sign as 'u', 'p' or 'µ'
    units = [w for w in raw if re.search(r"^[uµμp]m\W*$|\d[uµμp]m\W*$", w[4])]
    nums = [w for w in raw if w[5] >= 50 and re.search(r"^[{(]?\d{2,4}([uµμp]m)?\W*$", w[4])]
    # a number counts only with a unit word on its row within 1.5 text heights to the right (or itself ending in 'um')
    words = [w[:4] for w in units]
    for w in nums:
        h = w[3] - w[1]
        if re.search(r"[uµμp]m\W*$", w[4]) or any(abs((u[1] + u[3]) / 2 - (w[1] + w[3]) / 2) <= 0.6 * h and 0 <= u[0] - w[2] <= 1.5 * h
                                              for u in units):
            words.append(w[:4])
    # every value in this style reads '100 um'; a confident '100' (or '400', the usual misreading) alone also counts, its box
    # widened to the right by 1.3 x its width to take the unit
    for w in nums:
        if w[5] >= 70 and re.search(r"^[14]00$", w[4]):
            words.append((w[0], w[1], int(w[2] + 1.3 * (w[2] - w[0])), w[3]))
    words = list(dict.fromkeys(words))
    bare_nums = [w[:4] for w in nums]
    mn = im.min(axis=2).astype(np.int16)
    mx = im.max(axis=2).astype(np.int16)
    wm = ((mn >= 200) & (mx - mn <= 40)).astype(np.uint8)
    sub = wm[y0:, x0:]
    k = max(9, int(0.015 * W))
    hz = cv2.morphologyEx(sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(hz, 8)
    bars = [(x + x0, y + y0, x + w + x0, y + h + y0) for (x, y, w, h, a) in st[1:] if h <= 0.012 * H + 3 and 0.015 * W <= w <= 0.15 * W]
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(sub, 8)
    glyphs = [(x + x0, y + y0, x + w + x0, y + h + y0) for (x, y, w, h, a) in st2[1:] if 0.008 * H <= h <= 0.035 * H and w <= 2 * h]
    boxes = list(words)
    th = np.median([b[3] - b[1] for b in words]) if words else 0.02 * H
    # the bar: the white bar closest below a value word (horizontal overlap with the word, gap <= 2.5 text heights)
    for w in words:
        cand = [b for b in bars if min(w[2], b[2]) > max(w[0], b[0]) - 0.5 * (b[2] - b[0]) and 0 <= b[1] - w[3] <= 2.5 * th]
        if cand:
            b = min(cand, key=lambda b: b[1] - w[3])
            bw = b[2] - b[0]
            boxes.append((min(b[0], w[0]) - 0.1 * bw, w[1], max(b[2], w[2]) + 0.1 * bw, b[3]))
    out = []
    for (bx0, by0, bx1, by1) in boxes:
        p = 0.35 * th
        out.append(v906.clip_box(bx0 - p, by0 - p, bx1 + p, by1 + p, W, H))
    return out


def main():
    OUT.mkdir(exist_ok=True)
    N = pd.read_csv(V9 / "Independent_Evaluation/New_Records_Candidates.csv")
    V7M = PROJ / "v7/Experiments/annotation_masks_final"
    E7 = pd.read_csv(V7M / "annotation_elements.csv", keep_default_na=False)
    M7 = pd.read_csv(PROJ / "v7/Split_Manifest.csv", keep_default_na=False)
    S7 = pd.read_csv(V7M / "annotation_summary_final.csv", keep_default_na=False)
    id_typ, val_typ = v906.batch_stats(E7, M7.merge(S7[["image_id", "batch"]], on="image_id"))
    T = pd.read_csv(V7M / "batch_templates.csv")
    templ = {(r.batch, r.kind): (r.rx0, r.ry0, r.rx1, r.ry1) for r in T.itertuples()}
    v906.CFG.update({"images": str(IMG), "id_typ": id_typ, "val_typ": val_typ})
    tmp = Path(tempfile.mkdtemp())
    (tmp / "masks").mkdir()
    v906.V7M = tmp  # v9_06.work reads the "v7" mask from <V7M>/masks; here: the v7-procedure mask of this image
    rows = []
    for r in N.itertuples():
        iid = r.file
        number = r.meteorite_id[:3] + " " + r.meteorite_id[3:]
        _, H, W, _, els = v703.detect((str(IMG / iid), iid, number))
        E = v703b.filter_bars(pd.DataFrame(els)) if els else pd.DataFrame(columns=["kind"])
        acc = E[E.kind != "rejected"] if len(E) else E
        m = np.zeros((H, W), np.uint8)
        for e in acc.itertuples():
            m[e.y:e.y + e.h, e.x:e.x + e.w] = 255
        batch = f"{W}x{H}|{v703b.style(iid, number)}"
        kinds = set(acc.kind) if len(acc) else set()
        if "label_geometry" in kinds:
            kinds.add("sample_id")
        used_t = []
        for k in ("sample_id", "scale_bar", "scale_value"):
            t = templ.get((batch, k)) or templ.get((f"{W}x{H}", k))
            if k not in kinds and t is not None:
                x0, y0, x1, y1 = int(t[0] * W), int(t[1] * H), int(np.ceil(t[2] * W)), int(np.ceil(t[3] * H))
                m[y0:y1, x0:x1] = 255
                used_t.append(k)
        cv2.imwrite(str(tmp / "masks" / (Path(iid).stem + ".png")), m)
        route = ("OCR match" if "sample_id" in set(acc.kind) else "label geometry" if "label_geometry" in set(acc.kind)
                 else "batch template" if "sample_id" in used_t else "not flagged") if len(acc) or used_t else "not flagged"
        recs = E.to_dict("records") if len(E) else []
        _, W2, H2, adds, has_id, new = v906.work((iid, number, route, "microscope field", batch, recs))
        # N1: rebuild without the blue-bar rules; N2: scale overlay of this style
        adds = [a for a in adds if a["reason"] not in ("blue_bar", "blue_value")]
        im = cv2.imread(str(IMG / iid))
        for b in scale_overlay(im):
            adds.append({"image_id": iid, "reason": "new_style_scale", "x0": b[0], "y0": b[1], "x1": b[2], "y1": b[3], "text": ""})
        # N3: in this imaging style the only overlay is the scale value with its bar at the bottom right (seen on all 33 images).
        # The general v7/v9 boxes fell on bright or dark minerals in these images, so the mask is the N2 scale box alone; only
        # if N2 finds no scale value are the v7-procedure scale elements in the bottom-right corner used instead.
        n2 = [a for a in adds if a["reason"] == "new_style_scale"]
        new = np.zeros((H, W), np.uint8)
        kept_v7 = 0
        if n2:
            adds = n2
        else:
            adds = []
            for e in (acc.itertuples() if len(acc) else []):
                if e.kind in ("scale_value", "scale_bar") and e.x + e.w / 2 >= 0.45 * W and e.y + e.h / 2 >= 0.70 * H:
                    adds.append({"image_id": iid, "reason": f"v7_procedure_{e.kind}", "x0": e.x, "y0": e.y, "x1": e.x + e.w,
                                 "y1": e.y + e.h, "text": ""})
                    kept_v7 += 1
        # N5: the bar sits directly under its value in this style: every value box is extended down by 1.8 value heights and
        # sideways by 25 % of its width
        ext = []
        for a in adds:
            if a["reason"] in ("new_style_scale", "v7_procedure_scale_value"):
                w_, h_ = a["x1"] - a["x0"], a["y1"] - a["y0"]
                b = v906.clip_box(a["x0"] - 0.25 * w_, a["y0"], a["x1"] + 0.25 * w_, a["y1"] + 1.8 * h_, W, H)
                ext.append({**a, "reason": a["reason"] + "+bar_zone", "x0": b[0], "y0": b[1], "x1": b[2], "y1": b[3]})
        adds = adds + ext
        if not adds:
            # N4 style template: where neither N2 nor the v7 procedure finds the scale overlay, the box spanning the bottom-right
            # area where it sat in the other images of this style (x 50-99 %, y 78-99.5 % of the image)
            b = v906.clip_box(0.50 * W, 0.78 * H, 0.99 * W, 0.995 * H, W, H)
            adds = [{"image_id": iid, "reason": "style_template", "x0": b[0], "y0": b[1], "x1": b[2], "y1": b[3], "text": ""}]
        for a in adds:
            new[a["y0"]:a["y1"], a["x0"]:a["x1"]] = 255
        p = OUT / (Path(iid).stem + ".png")
        cv2.imwrite(str(p), new)
        eff = sorted({a["reason"] for a in adds})
        words_found = any(a["reason"] == "new_style_scale" for a in adds)
        rows.append({"image_id": iid, "meteorite_id": r.meteorite_id, "width": W, "height": H, "v7_procedure_route": route,
                     "v7_procedure_elements": ";".join(sorted(set(acc.kind))) if len(acc) else "",
                     "v7_templates_used": ";".join(used_t), "v9_rules_applied": ";".join(eff),
                     "v7_procedure_mask_fraction": round(float((m > 0).mean()), 5), "v7_procedure_boxes_kept": kept_v7, "mask_fraction": round(float((new > 0).mean()), 5),
                     "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "mask_file": f"masks_new_records/{p.name}"})
        print(iid, route, rows[-1]["v7_procedure_elements"], eff, rows[-1]["mask_fraction"], flush=True)
    pd.DataFrame(rows).to_csv(HERE / "New_Records_Mask_Manifest.csv", index=False)


if __name__ == "__main__":
    main()
