#!/usr/bin/env python3
"""Physical scale (micrometres per pixel) of every image, from the burned-in scale bar and the magnification.

Rules, in this order (column 'source'):
  blue_200um  whole-section scans ('30x'): the blue bar marked 200 um, measured by colour (09a_blue_bars.py; found on 432 of 432)
  bar_read    detected bar with a legible value (for 640-pixel-wide images of known magnification only if it lies within 35 % of the
              median of that magnification; otherwise the detected bar is taken to be wrong)
  mag_640     640-pixel-wide images with a known magnification of 1.25x, 2.5x or 5x: the median scale measured from the bars of that
              magnification
  bar_1mm     detected bar whose value was not legible: 1 mm, the value on nearly all bars
  size_mag    no usable bar: median of the images with the same width and magnification (at least 5, spread < 15 %)
  size_only   no usable bar and no magnification: median of the images with the same width and height (same conditions)
  none        unknown: the image is left at its own resolution
OCR readings of '4 mm', '41 mm', '14 mm' and '414 mm' are misread '1 mm' labels (checked by eye on 22 of them, 22 of 22), so they count
as 1 mm. A bar longer than 90 % of the image width is a frame line and is not used.
The magnification comes from the catalogue description; if it is missing there, from the file name (2.5x, 2pt5x, 2_5x).
The script uses no class label.

    python3 09_physical_scale.py --dims dims.csv --elements annotation_masks_final/annotation_elements.csv \
        --image-table audit/image_table.csv --blue-bars scale/blue_bars.csv --out scale/physical_scale.csv
"""
import argparse
import re

import numpy as np
import pandas as pd


def mag_from_name(n):
    n = n.lower()
    m = re.search(r"(?<![0-9])([0-9]{1,2})(?:pt|\.|_)(0|25|5)_?x", n)
    if m:
        return float(f"{m[1]}.{m[2]}")
    m = re.search(r"[_\- ]([0-9]{1,2})x", n)
    return float(m[1]) if m else np.nan


def value_um(o):
    """Micrometres, or NaN if the reading is not a value that occurs on the bars."""
    o = str(o).lower().replace(" ", "").strip("“”\"',.;:»¢\\-+|«")
    if re.fullmatch(r"[1il!|]{1,2}mm\w{0,2}", o) or o == "inm" or re.fullmatch(r"(4|41|14|414|4\.1)mm\w{0,2}", o):
        return 1000.0
    m = re.fullmatch(r"0?[.:](5|25|2|1)mm\w{0,2}", o)
    if m:
        return float("0." + m[1]) * 1000
    m = re.fullmatch(r"(50|100|200|250|500)(um|µm|μm|pm)\w?", o)
    return float(m[1]) if m else np.nan


def main():
    ap = argparse.ArgumentParser()
    for k in ("--dims", "--elements", "--image-table", "--blue-bars", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.dims)
    t = pd.read_csv(a.image_table, dtype=str, keep_default_na=False)[["image_id", "description"]]
    e = pd.read_csv(a.elements, dtype=str, keep_default_na=False, usecols=["image_id", "kind", "w", "h", "ocr", "ocr_conf"])
    e = e[e.kind.isin(["scale_bar", "scale_value"])].copy()
    for c in ("w", "h", "ocr_conf"):
        e[c] = e[c].astype(float)
    d = d.merge(t, on="image_id", how="left")
    b = e[e.kind == "scale_bar"].assign(bar_px=lambda x: x[["w", "h"]].max(axis=1)).merge(d[["image_id", "W"]], on="image_id")
    b = b[b.bar_px < 0.9 * b.W].sort_values("bar_px").groupby("image_id").tail(1)[["image_id", "bar_px"]]
    v = e[e.kind == "scale_value"].assign(value_um=lambda x: x.ocr.map(value_um)).dropna(subset=["value_um"])
    v = v.sort_values("ocr_conf").groupby("image_id").tail(1)[["image_id", "value_um"]]
    d = d.merge(b, on="image_id", how="left").merge(v, on="image_id", how="left")
    md = d.description.fillna("").str.extract(r"([0-9]+(?:\.[0-9]+)?)\s*[xX]\s*[Mm]ag")[0].astype(float)
    d["magnification"] = md.fillna(d.image_id.map(mag_from_name))
    d["um_per_px"], d["source"] = np.nan, "none"

    def put(mask, val, name):
        mask = mask & d.um_per_px.isna() & pd.Series(val, index=d.index).notna()
        d.loc[mask, "um_per_px"] = pd.Series(val, index=d.index)[mask]
        d.loc[mask, "source"] = name

    read = d.value_um / d.bar_px
    med640 = pd.Series(np.nan, index=d.index)
    for mag in (1.25, 2.5, 5.0):
        m = (d.W == 640) & (d.magnification == mag)
        r = read[m].dropna()
        if len(r) >= 20:
            print(f"640 px, {mag}x: median {r.median():.3f} um/px from {len(r)} bars; within 2 % of it: {(abs(r / r.median() - 1) < .02).mean():.1%}")
            med640[m] = r.median()
    blue = d[["image_id"]].merge(pd.read_csv(a.blue_bars)[["image_id", "blue_bar_px"]], on="image_id", how="left").blue_bar_px.to_numpy()
    put(pd.Series(~np.isnan(blue), index=d.index), 200.0 / blue, "blue_200um")
    put(med640.isna() | ((read / med640 - 1).abs() < .35), read, "bar_read")
    put(med640.notna(), med640, "mag_640")
    put(d.bar_px.notna(), 1000.0 / d.bar_px, "bar_1mm")
    known = d[d.source.isin(["bar_read", "bar_1mm", "mag_640"])]
    for keys, name in ((["W", "magnification"], "size_mag"), (["W", "H"], "size_only")):
        g = known.groupby(keys).um_per_px.agg(med="median", n="size", q1=lambda s: s.quantile(.1), q9=lambda s: s.quantile(.9)).reset_index()
        g = g[(g.n >= 5) & ((g.q9 - g.q1) / g.med < .15)]
        put(d.um_per_px.isna(), d.merge(g, on=keys, how="left").med.to_numpy(), name)
    bad = (d.um_per_px < .2) | (d.um_per_px * d.W > 40000)  # field of view above 4 cm or below optical resolution
    d.loc[bad, ["um_per_px", "source"]] = [np.nan, "none"]
    d["field_width_mm"] = (d.um_per_px * d.W / 1000).round(2)
    d["um_per_px"] = d.um_per_px.round(4)
    d[["image_id", "W", "H", "magnification", "bar_px", "value_um", "um_per_px", "field_width_mm", "source"]].to_csv(a.out, index=False)
    print(d.source.value_counts().to_dict())
    print(d.groupby("source").um_per_px.describe(percentiles=[.05, .5, .95])[["count", "5%", "50%", "95%"]].round(2).to_string())


if __name__ == "__main__":
    main()
