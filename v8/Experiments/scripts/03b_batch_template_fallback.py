#!/usr/bin/env python3
"""Fill gaps in the annotation masks with batch templates (brief 3.1: 'predefined annotation regions').

Overlays were burned in by the same software within an imaging batch, so within a batch the meteorite number and
the scale bar sit at the same relative position. A batch is defined by (image width, image height, file-naming
style; see 07_metadata_shortcut_baselines.file_style without the meteorite number).

Templates are built per batch and, as a second level, per image size alone (used only when the batch itself has
no template). Geometry-only label lines count as meteorite-number detections here.
For each batch and element kind (sample_id, scale_bar, scale_value) with >= 5 detections whose
relative boxes agree (interquartile range of each relative coordinate <= 0.04), the template is the median
relative box, enlarged by 15 % of its size on each side. Images of that batch in which the element was NOT
detected receive the template box. Nothing is added when a batch has too few or inconsistent detections.

Final masks are rebuilt from the accepted elements after the final bar rule (filter_bars) and the templates.
Writes a new mask folder (detector masks untouched) and annotation_summary_final.csv with a 'fallback_*' column
for every element kind.

    python3 03b_batch_template_fallback.py --det-dir annotation_masks --image-table audit/image_table.csv \
        --hashes duplicates/image_hashes.csv --out-dir annotation_masks_final
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

KINDS = ["sample_id", "scale_bar", "scale_value"]
TEXT_KINDS = {"sample_id", "scale_value", "other_text", "label_geometry"}


def filter_bars(E: pd.DataFrame) -> pd.DataFrame:
    """Final bar rule (applied to the detector's elements): white bars as detected; a black bar only when the image
    has no white bar and the black bar lies directly under/over a recognised scale value (horizontal overlap >= 50 %
    of the bar, vertical gap <= 1.5 x the value's height), at most one; then at most two bars per image (longest)."""
    keep = []
    for img, g in E.groupby("image_id", sort=False):
        bars = g[(g.type == "bar") & (g.kind == "scale_bar")]
        white = bars[bars.polarity == "white"]
        vals = g[g.kind == "scale_value"]
        chosen = list(white.index)
        if not chosen and len(vals):
            cand = []
            for i, b in bars[bars.polarity == "black"].iterrows():
                for _, v in vals.iterrows():
                    ov = max(0, min(b.x + b.w, v.x + v.w) - max(b.x, v.x)) / max(b.w, 1)
                    gap = max(0, max(b.y, v.y) - min(b.y + b.h, v.y + v.h))
                    if ov >= 0.5 and gap <= 1.5 * v.h:
                        cand.append((b.w, i))
            chosen = [i for _, i in sorted(cand, reverse=True)[:1]]
        chosen = sorted(chosen, key=lambda i: -bars.loc[i, "w"])[:2]
        drop = set(bars.index) - set(chosen)
        keep.append(g.assign(kind=[("rejected" if i in drop else k) for i, k in zip(g.index, g.kind)]))
    return pd.concat(keep)


def style(image_id: str, sample_number: str) -> str:
    s = str(image_id)
    digits = re.sub(r"\D", "", str(sample_number))
    s = s.replace(digits, "#") if digits else s
    s = re.sub(r"\d", "9", s)
    s = re.sub(r"^[A-Za-z]{3,5}", "A", s)
    return s.lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det-dir", required=True)
    ap.add_argument("--image-table", required=True)
    ap.add_argument("--hashes", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    det, out = Path(a.det_dir), Path(a.out_dir)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(det / "annotation_summary.csv", keep_default_na=False)
    E = pd.read_csv(det / "annotation_elements.csv", keep_default_na=False)
    T = pd.read_csv(a.image_table, keep_default_na=False, dtype=str)[["image_id", "sample_number"]]
    S = S.merge(T.rename(columns={"sample_number": "sn"}), on="image_id", how="left")
    S["batch"] = [f"{w}x{h}|{style(i, sn)}" for i, sn, w, h in zip(S.image_id, S.sn, S.width, S.height)]
    S["size_batch"] = [f"{w}x{h}" for w, h in zip(S.width, S.height)]
    E = filter_bars(E.copy())
    S["has_scale_bar"] = S.image_id.isin(set(E.loc[(E.type == "bar") & (E.kind == "scale_bar"), "image_id"]))
    E_out = E.copy()
    E.loc[E.kind == "label_geometry", "kind"] = "sample_id"  # geometric label lines sit where the number sits
    acc = E[E.kind.isin(KINDS)].merge(S[["image_id", "width", "height", "batch", "size_batch"]], on="image_id")
    acc["rx0"], acc["ry0"] = acc.x / acc.width, acc.y / acc.height
    acc["rx1"], acc["ry1"] = (acc.x + acc.w) / acc.width, (acc.y + acc.h) / acc.height
    templates = {}
    for (b, k), g in list(acc.groupby(["batch", "kind"])) + list(acc.groupby(["size_batch", "kind"])):
        g = g.sort_values("rx0").drop_duplicates("image_id")  # one box per image (the left-most)
        if len(g) < 5:
            continue
        q = g[["rx0", "ry0", "rx1", "ry1"]]
        iqr = (q.quantile(0.75) - q.quantile(0.25)).max()
        if iqr > 0.04:
            continue
        med = q.median()
        w, h = med.rx1 - med.rx0, med.ry1 - med.ry0
        templates[(b, k)] = (max(0, med.rx0 - 0.15 * w), max(0, med.ry0 - 0.15 * h),
                             min(1, med.rx1 + 0.15 * w), min(1, med.ry1 + 0.15 * h), len(g))
    acc_el = E_out[(E_out.kind != "rejected")]
    by_img = {}
    for e in acc_el.itertuples(index=False):
        by_img.setdefault(e.image_id, []).append((int(e.x), int(e.y), int(e.w), int(e.h)))
    geom_ids = set(E.loc[(E.mode != "batch_template") & (E.kind == "sample_id") & (E.type == "text_line"), "image_id"]) if "mode" in E else set()
    rows = []
    for r in S.itertuples(index=False):
        m = np.zeros((r.height, r.width), np.uint8)  # rebuilt from the accepted elements
        for e in by_img.get(r.image_id, []):
            m[e[1]:e[1] + e[3], e[0]:e[0] + e[2]] = 255
        fb = {}
        for k in KINDS:
            have = bool(getattr(r, {"sample_id": "has_sample_id", "scale_bar": "has_scale_bar", "scale_value": "has_scale_value"}[k]))
            if k == "sample_id":
                have = have or r.image_id in geom_ids
            t = templates.get((r.batch, k)) or templates.get((r.size_batch, k))
            fb[k] = False
            if not have and t is not None:
                x0, y0, x1, y1 = int(t[0] * r.width), int(t[1] * r.height), int(np.ceil(t[2] * r.width)), int(np.ceil(t[3] * r.height))
                m[y0:y1, x0:x1] = 255
                fb[k] = True
        cv2.imwrite(str(out / "masks" / (Path(r.image_id).stem + ".png")), m)
        rows.append({**r._asdict(), **{f"fallback_{k}": fb[k] for k in KINDS}, "mask_fraction_final": round(float((m > 0).mean()), 5)})
    R = pd.DataFrame(rows)
    R["id_masked"] = R.has_sample_id | R.fallback_sample_id
    R["scale_masked"] = R.has_scale_bar | R.has_scale_value | R.fallback_scale_bar | R.fallback_scale_value
    R.to_csv(out / "annotation_summary_final.csv", index=False)
    # elements file for 04_make_masked_images.py: detected elements + template boxes as extra elements
    extra = []
    for r in R.itertuples(index=False):
        for k in KINDS:
            if getattr(r, f"fallback_{k}"):
                t = templates.get((r.batch, k)) or templates[(r.size_batch, k)]
                x0, y0 = int(t[0] * r.width), int(t[1] * r.height)
                extra.append({"image_id": r.image_id, "polarity": "template", "mode": "batch_template", "type": "template",
                              "kind": k, "x": x0, "y": y0, "w": int(np.ceil(t[2] * r.width)) - x0,
                              "h": int(np.ceil(t[3] * r.height)) - y0, "n_glyphs": 0, "ocr": "", "ocr_conf": 0, "id_match": 0})
    pd.concat([E_out, pd.DataFrame(extra)], ignore_index=True).to_csv(out / "annotation_elements.csv", index=False)
    pd.DataFrame([{"batch": b, "kind": k, "rx0": t[0], "ry0": t[1], "rx1": t[2], "ry1": t[3], "n_detections": t[4]}
                  for (b, k), t in templates.items()]).to_csv(out / "batch_templates.csv", index=False)
    print(f"images {len(R)} | batches {S.batch.nunique()} | templates {len(templates)}")
    for k in KINDS:
        print(f"  {k:12s} detected {R[f'has_{k}'].mean():.3f}  + template {R[f'fallback_{k}'].mean():.3f}")
    print(f"  meteorite number masked (detected or template): {R.id_masked.mean():.3f}")
    print(f"  scale bar or value masked:                      {R.scale_masked.mean():.3f}")
    print(f"  final mask fraction: mean {R.mask_fraction_final.mean():.4f}, median {R.mask_fraction_final.median():.4f}, "
          f"95th pct {R.mask_fraction_final.quantile(0.95):.4f}")
    print(R.groupby("illumination")[["id_masked", "scale_masked", "mask_fraction_final"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
