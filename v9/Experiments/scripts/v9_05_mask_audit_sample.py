#!/usr/bin/env python3
"""v9 brief, annotation-mask audit: stratified 250-image sample, review sheets for human reviewers and the review form.

Inputs (read only): v7/Split_Manifest.csv, v7/Experiments/annotation_masks_final/ (v7 masks, element and
summary tables), the NASA metadata snapshot drive_data/Antarctic_Meteorites/Data/antarctic_full_dataset.json (collection season =
'year' of the sample record) and the original images (from antarctic_meteorite_images-001.zip, or a folder with the extracted files).
Nothing in v7/ or the image zip is changed.

Sampling frame: the 7,547 images of the 7,555 that are not excluded in Split_Manifest.csv (8 excluded images are never used in any
experiment).

Design (fixed seed 20261220):
  Part 1, stratified random sample (200 images).
    Primary strata h = illumination (PPL, XPL, RL, unassigned) x acquisition (whole-section scan = '30X' in the file name and width
    > 1,000 px, i.e. the 432 scans that carry the blue 200-um bar; otherwise microscope field) x route by which v7 masked the meteorite
    number (OCR match, label geometry, batch template, not flagged). 19 non-empty strata.
    Allocation: n_h proportional to sqrt(N_h), at least 2 per stratum (all images when N_h < 2), largest remainders to reach 200.
    Square-root allocation over-represents the small, riskier strata (scans, template-only and unflagged labels); population rates
    are therefore estimated with design weights w = N_h / n_h.
    Within a stratum images are drawn in a seeded random order, skipping an image whose fall (pairing group) is already in the sample
    while other falls remain, so the draw spreads over falls.
  Part 2, coverage supplement (50 images, weight not defined; reported separately).
    Purposive, to make sure every level listed below appears at least the stated number of times in the 250 images. For each
    unmet requirement (in the order listed), images that meet it are drawn in seeded random order, preferring a fall not yet sampled.
    Remaining slots go to images that add the most new levels of fine type, fall, imaging batch and naming family.
    Requirements: each broad group >= 6; each illumination >= 8 (unassigned >= 3); whole-section scans >= 20; v7 route template >= 12,
    not flagged >= 20, geometry >= 10; label colour black >= 8, grey (low-contrast white) >= 5; label at top >= 8; each image size
    with >= 100 images >= 3; each naming family with >= 40 images >= 1; each mask-area bin >= 6; each collection-season bin >= 6;
    each of the 32 benchmark types >= 2; JPEG files with upper-case or '.jpeg' extension >= 4.

Recorded per image (strata columns of Annotation_Audit_Manifest.csv):
  broad group, fine type, fall (pairing group), illumination, image size and size class, imaging batch (v7 03b: size + naming style),
  naming family (naming style with illumination and magnification tokens removed), file extension, acquisition (scan / field),
  v7 label position and colour (from the accepted meteorite-number element: white = strict white overlay, grey = local-contrast
  white, black, template = batch template box, colour not measured), v7 mask fraction and bin, collection season (year) and bin.

Review sheets (one audit item per page, A4 landscape at about 150 dpi, in random audit order):
  1 original | 2 original with the v7 mask outlined in red | 3 masked image as used in the experiments (constant fill with the median
  colour of the unmasked pixels, 04_make_masked_images.py) and, enlarged, 4 the top 18 % and 5 the bottom 30 % of the masked image
  (the zones where every overlay seen in v7 sat). The type and group are not shown. The expected meteorite number is.
Written as review_sheets/pages/A###.jpg and as PDF volumes of 50 pages (review_sheets/Annotation_Audit_Sheets_A001-A050.pdf, ...).
The review form template (one row per audit item, answers empty) and its codebook are written too.

    python3 v9_05_mask_audit_sample.py --images <zip or folder> [--masks <mask folder>] [--out ../../Annotation_Validation]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V9 = HERE.parents[1]
PROJ = V9.parent
V7 = PROJ / "v7"
V7M = V7 / "Experiments/annotation_masks_final"
SEED = 20261220
N_MAIN, N_SUPP = 200, 50
ILL_TOKENS = r"(ppl|xpl|xn|rl|refl|ref|rpl|pl|xp)"


# ----------------------------------------------------------------------------------------------------------- attributes
def style(image_id: str, sample_number: str) -> str:
    """Naming style as in v7 03b_batch_template_fallback.style (meteorite number -> '#', digits -> 9, area code -> 'A')."""
    s = str(image_id)
    digits = re.sub(r"\D", "", str(sample_number))
    s = s.replace(digits, "#") if digits else s
    s = re.sub(r"\d", "9", s)
    s = re.sub(r"^[A-Za-z]{3,5}", "A", s)
    return s.lower()


def naming_family(st: str) -> str:
    """Naming style without illumination and magnification tokens (one family = one naming convention / imaging campaign)."""
    s = st.rsplit(".", 1)[0]
    s = re.sub(r"9+(pt|\.)?9*x(?=$|[_\-. ])", "<mag>", s)
    s = re.sub(rf"(?<=[#_\-. 9a-z]){ILL_TOKENS}(?=$|[_\-. 9])", "<ill>", s)
    s = re.sub(rf"^(a#){ILL_TOKENS}", r"\1<ill>", s)
    s = re.sub(r"9+", "9", s)
    return s


def size_class(w: int, h: int) -> str:
    L = max(w, h)
    return "<=500 px" if L <= 500 else "501-720 px" if L <= 720 else "721-1000 px" if L <= 1000 else ">1000 px"


def area_bin(f: float) -> str:
    if f <= 0:
        return "0 (nothing masked)"
    for hi, lab in ((0.02, "(0,2%]"), (0.04, "(2,4%]"), (0.06, "(4,6%]"), (0.08, "(6,8%]")):
        if f <= hi:
            return lab
    return ">8%"


def season_bin(y: int) -> str:
    for hi, lab in ((1984, "<=1984"), (1989, "1985-89"), (1994, "1990-94"), (1999, "1995-99"), (2004, "2000-04"),
                    (2009, "2005-09"), (2014, "2010-14")):
        if y <= hi:
            return lab
    return ">=2015"


def label_attributes(E: pd.DataFrame, dims: pd.DataFrame) -> pd.DataFrame:
    """Position and colour of the v7 meteorite-number element of every image (OCR or geometry first, template otherwise)."""
    acc = E[E.kind.isin(["sample_id", "label_geometry"])].merge(dims, on="image_id")
    acc["pri"] = np.where(acc.polarity == "template", 1, 0)
    acc = acc.sort_values(["image_id", "pri", "w"], ascending=[True, True, False]).drop_duplicates("image_id")
    xc = (acc.x + acc.w / 2) / acc.width
    yc = (acc.y + acc.h / 2) / acc.height
    v = np.where(yc < 0.5, "top", "bottom")
    hpos = np.where(xc < 1 / 3, "left", np.where(xc > 2 / 3, "right", "centre"))
    colour = np.select([acc.polarity == "template", acc.polarity == "black", acc["mode"] == "local"],
                       ["template (colour not measured)", "black", "grey (low-contrast white)"], "white")
    return pd.DataFrame({"image_id": acc.image_id, "label_position": [f"{a}-{b}" for a, b in zip(v, hpos)],
                         "label_colour": colour, "label_rel_y": yc.round(3), "label_rel_x": xc.round(3)})


def build_frame() -> pd.DataFrame:
    M = pd.read_csv(V7 / "Split_Manifest.csv", keep_default_na=False)
    S = pd.read_csv(V7M / "annotation_summary_final.csv", keep_default_na=False)
    E = pd.read_csv(V7M / "annotation_elements.csv", keep_default_na=False)
    E = E[E.kind != "rejected"]
    meta = json.load(open(PROJ / "drive_data/Antarctic_Meteorites/Data/antarctic_full_dataset.json"))["samples"]
    year = {r["sample_number"]: int(r["year"]) for r in meta}
    d = M[M.excluded_reason == ""].copy()
    d["illumination"] = d.illumination.replace("", "unassigned")
    d["acquisition"] = np.where(d.image_id.str.contains("30X", case=False) & (d.width > 1000), "whole-section scan", "microscope field")
    tb = lambda c: S[c].astype(str) == "True"
    geo = set(E.loc[E.kind == "label_geometry", "image_id"])
    S["v7_id_route"] = np.select([tb("has_sample_id"), S.image_id.isin(geo), tb("fallback_sample_id")],
                                 ["OCR match", "label geometry", "batch template"], "not flagged")
    S["v7_scale_route"] = np.select([tb("has_scale_bar") | tb("has_scale_value"), tb("fallback_scale_bar") | tb("fallback_scale_value")],
                                    ["detected", "batch template"], "not masked")
    d = d.merge(S[["image_id", "batch", "v7_id_route", "v7_scale_route", "mask_fraction_final"]], on="image_id", how="left")
    d = d.merge(label_attributes(E, d[["image_id", "width", "height"]]), on="image_id", how="left")
    d["label_position"] = d.label_position.fillna("none detected")
    d["label_colour"] = d.label_colour.fillna("none detected")
    d["naming_style"] = [style(i, n) for i, n in zip(d.image_id, d.sample_number)]
    d["naming_family"] = d.naming_style.map(naming_family)
    d["file_extension"] = d.image_id.str.rsplit(".", n=1).str[-1]
    d["image_size"] = d.width.astype(str) + "x" + d.height.astype(str)
    d["size_class"] = [size_class(w, h) for w, h in zip(d.width, d.height)]
    d["v7_mask_fraction"] = d.annotation_mask_fraction.astype(float)
    d["mask_area_bin"] = d.v7_mask_fraction.map(area_bin)
    d["season_year"] = d.sample_number.map(year)
    assert d.season_year.notna().all(), "season missing"
    d["season_year"] = d.season_year.astype(int)
    d["season_bin"] = d.season_year.map(season_bin)
    d["stratum"] = d.illumination + " | " + d.acquisition + " | " + d.v7_id_route
    return d.reset_index(drop=True)


# ------------------------------------------------------------------------------------------------------------- sampling
def allocate(N: pd.Series, n: int) -> pd.Series:
    r = np.sqrt(N.astype(float))
    raw = r / r.sum() * n
    a = np.minimum(np.maximum(np.floor(raw), 2), N).astype(int)
    while a.sum() > n:  # trim the largest allocations if the minimum pushed the total over n
        k = (a - raw).where(a > 2, -np.inf).idxmax() if (a > 2).any() else a.idxmax()
        a[k] -= 1
    rem = (raw - a).where(a < N, -np.inf)
    while a.sum() < n:
        k = rem.idxmax()
        a[k] += 1
        rem[k] = -np.inf if a[k] >= N[k] else rem[k] - 1
    return a


def draw_main(d: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    N = d.groupby("stratum").size()
    n = allocate(N, N_MAIN)
    used_falls, rows = set(), []
    for h in sorted(N.index):
        g = d[d.stratum == h]
        order = g.index[rng.permutation(len(g))]
        picked = []
        for i in order:
            if len(picked) == n[h]:
                break
            if d.at[i, "fall_group_id"] not in used_falls:
                picked.append(i)
                used_falls.add(d.at[i, "fall_group_id"])
        for i in order:  # only if the stratum has too few new falls
            if len(picked) == n[h]:
                break
            if i not in picked:
                picked.append(i)
                used_falls.add(d.at[i, "fall_group_id"])
        for i in picked:
            rows.append({"idx": i, "sample_part": "1 stratified random", "N_stratum": int(N[h]), "n_stratum": int(n[h]),
                         "design_weight": round(N[h] / n[h], 3), "selection_reason": "random within stratum"})
    return pd.DataFrame(rows)


def requirements(d: pd.DataFrame):
    req = []
    for v in sorted(d.coarse_label.unique()):
        req.append((f"broad group = {v}", d.coarse_label == v, 6))
    for v in sorted(d.illumination.unique()):
        req.append((f"illumination = {v}", d.illumination == v, 3 if v == "unassigned" else 8))
    req.append(("whole-section scan", d.acquisition == "whole-section scan", 20))
    for v, k in (("batch template", 12), ("not flagged", 20), ("label geometry", 10)):
        req.append((f"v7 route = {v}", d.v7_id_route == v, k))
    req.append(("label colour = black", d.label_colour == "black", 8))
    req.append(("label colour = grey", d.label_colour == "grey (low-contrast white)", 5))
    req.append(("label at top", d.label_position.str.startswith("top"), 8))
    for v, c in d.image_size.value_counts().items():
        if c >= 100:
            req.append((f"image size = {v}", d.image_size == v, 3))
    for v, c in d.naming_family.value_counts().items():
        if c >= 40:
            req.append((f"naming family = {v}", d.naming_family == v, 1))
    for v in sorted(d.mask_area_bin.unique()):
        req.append((f"mask area = {v}", d.mask_area_bin == v, 6))
    for v in sorted(d.season_bin.unique()):
        req.append((f"season = {v}", d.season_bin == v, 6))
    for v in sorted(d.loc[d.subset == "min50", "fine_label"].unique()):
        req.append((f"type = {v}", d.fine_label == v, 2))
    req.append(("extension JPG/jpeg", d.file_extension != "jpg", 4))
    return req


def draw_supplement(d: pd.DataFrame, main: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    chosen = list(main.idx)
    used_falls = set(d.loc[chosen, "fall_group_id"])
    rows = []
    for name, mask, k in requirements(d):
        have = int(mask[chosen].sum())
        if have >= k:
            continue
        cand = d.index[mask & ~d.index.isin(chosen)]
        cand = cand[rng.permutation(len(cand))]
        new = [i for i in cand if d.at[i, "fall_group_id"] not in used_falls] + [i for i in cand if d.at[i, "fall_group_id"] in used_falls]
        for i in new[: k - have]:
            if len(rows) >= N_SUPP:
                break
            chosen.append(i)
            used_falls.add(d.at[i, "fall_group_id"])
            rows.append({"idx": i, "sample_part": "2 coverage supplement", "selection_reason": f"coverage: {name}"})
    unmet = [(n, int(m[chosen].sum()), k) for n, m, k in requirements(d) if m[chosen].sum() < k]
    if unmet:
        raise SystemExit(f"coverage requirements not met within {N_SUPP} images: {unmet}")
    keys = ["fine_label", "fall_group_id", "batch", "naming_family"]
    seen = {k: set(d.loc[chosen, k]) for k in keys}
    pool = d.index[~d.index.isin(chosen)]
    while len(rows) < N_SUPP:
        gain = sum((~d.loc[pool, k].isin(seen[k])).astype(int).values for k in keys)
        best = pool[gain == gain.max()]
        i = best[rng.integers(len(best))]
        chosen.append(i)
        for k in keys:
            seen[k].add(d.at[i, k])
        pool = pool[pool != i]
        rows.append({"idx": i, "sample_part": "2 coverage supplement", "selection_reason": "coverage: most new levels (type, fall, batch, naming family)"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------- images
class Images:
    def __init__(self, src: str):
        p = Path(src)
        self.zip = zipfile.ZipFile(p) if p.is_file() else None
        self.dir = None if self.zip else p
        if self.zip:
            self.names = {Path(n).name: n for n in self.zip.namelist()}

    def raw(self, image_id: str) -> bytes:
        return self.zip.read(self.names[image_id]) if self.zip else (self.dir / image_id).read_bytes()

    def read(self, image_id: str) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(self.raw(image_id), np.uint8), cv2.IMREAD_COLOR)


def masked(img: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Exactly the fill of v7 04_make_masked_images.py: median of the unmasked pixels, constant colour."""
    bg = img[m == 0] if (m == 0).any() else img.reshape(-1, 3)
    out = img.copy()
    out[m > 0] = np.median(bg, axis=0).astype(np.uint8)
    return out


def outline(img: np.ndarray, m: np.ndarray) -> np.ndarray:
    c = img.copy()
    t = max(2, int(round(max(img.shape[:2]) / 400)))
    cnts, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(c, cnts, -1, (0, 0, 255), t)
    return c


def fit(img: np.ndarray, W: int, H: int, max_up: float = 3.0) -> np.ndarray:
    s = min(W / img.shape[1], H / img.shape[0], max_up)
    return cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


def put(canvas, img, x, y):
    h, w = img.shape[:2]
    canvas[y:y + h, x:x + w] = img


def text(canvas, s, x, y, scale=0.8, colour=(0, 0, 0), th=2):
    cv2.putText(canvas, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, th, cv2.LINE_AA)


PAGE_W, PAGE_H = 1754, 1240  # A4 landscape at 150 dpi


def page(r, img: np.ndarray, m: np.ndarray, title_extra: str = "", mask_label: str = "v7 mask") -> np.ndarray:
    P = np.full((PAGE_H, PAGE_W, 3), 255, np.uint8)
    H0, W0 = img.shape[:2]
    cv2.rectangle(P, (0, 0), (PAGE_W, 46), (40, 40, 40), -1)
    text(P, f"{r.audit_id}   expected meteorite number: {r.sample_number}", 14, 32, 0.85, (255, 255, 255), 2)
    info = f"{r.image_id} | {r.illumination} | {W0}x{H0} px | {r.acquisition}{title_extra}"
    (tw, _), _ = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    text(P, info, PAGE_W - 12 - tw, 30, 0.55, (200, 230, 255), 1)
    mk = masked(img, m)
    pw, ph, y0 = 570, 430, 80
    for k, (im, cap) in enumerate(((img, "1 Original"), (outline(img, m), f"2 {mask_label} outlined in red"),
                                   (mk, "3 Masked image (median-colour fill, as in experiments)"))):
        f = fit(im, pw, ph, 1.0 if max(im.shape[:2]) > 400 else 1.5)
        x = 8 + k * (pw + 12) + (pw - f.shape[1]) // 2
        text(P, cap, 8 + k * (pw + 12), 72, 0.6)
        put(P, f, x, y0 + (ph - f.shape[0]) // 2)
    # enlarged label zones of the masked image
    top = mk[: int(np.ceil(0.18 * H0))]
    bot = mk[int(0.70 * H0):]
    yz = y0 + ph + 34
    text(P, "4 Top 18 % of the masked image (enlarged)", 8, yz - 8, 0.6)
    ft = fit(top, PAGE_W - 16, 250)
    put(P, ft, 8, yz)
    cv2.rectangle(P, (7, yz - 1), (8 + ft.shape[1], yz + ft.shape[0]), (160, 160, 160), 1)
    yb = yz + ft.shape[0] + 34
    text(P, "5 Bottom 30 % of the masked image (enlarged)", 8, yb - 8, 0.6)
    fb = fit(bot, PAGE_W - 16, PAGE_H - yb - 40)
    put(P, fb, 8, yb)
    cv2.rectangle(P, (7, yb - 1), (8 + fb.shape[1], yb + fb.shape[0]), (160, 160, 160), 1)
    text(P, "Form: Q1 meteorite number removed | Q2 other text removed | Q3 scale bar/value removed | Q4 institutional markings | "
            "Q5 petrography masked | Q6 boundary | Q7 artifacts | comment | initials", 8, PAGE_H - 12, 0.5, (90, 90, 90), 1)
    return P


FORM_COLS = ["audit_id", "image_id", "sheet_file", "sheet_page", "expected_meteorite_number",
             "Q1_meteorite_number_fully_removed", "Q2_other_text_removed", "Q3_scale_bar_and_value_removed",
             "Q4_residual_institutional_markings", "Q5_petrographic_structure_unnecessarily_masked", "Q6_mask_boundary_quality",
             "Q7_processing_artifacts", "free_comment", "reviewer_initials", "review_date"]

CODEBOOK = """# Annotation mask audit: review form codebook

One row per audit item (A001-A250) in `Annotation_Audit_Form_template.csv`. Each reviewer copies the template, fills it
and saves it as `Annotation_Audit_Form_<initials>.csv`. The review sheets (one page per item, same order) are the PDFs in
`review_sheets/`; panel numbers below refer to the page.

Judge the **masked image** (panels 3, 4 and 5). Panel 2 shows where the mask lies. Type and group are deliberately not shown.

| Column | Allowed answers | Meaning |
|---|---|---|
| Q1_meteorite_number_fully_removed | `yes` / `partly visible` / `fully visible` / `no number on original` / `unsure` | Is any character of the printed meteorite number (expected number in the page header) still legible or recognisable in the masked image? `partly visible` = some characters or glyph fragments remain. |
| Q2_other_text_removed | `yes` / `partly visible` / `fully visible` / `no other text on original` / `unsure` | Any other printed text (magnification, section number, dates, initials, file text) apart from the meteorite number and the scale value. |
| Q3_scale_bar_and_value_removed | `yes` / `bar visible` / `value visible` / `bar and value visible` / `partly visible` / `no scale bar on original` / `unsure` | Scale bar (white, black or blue) and its value ("1 mm", "200 µm"). |
| Q4_residual_institutional_markings | `none` / `present` / `unsure` | Logos, stamps, borders or frames added by the imaging software, coloured marks, arrows, rulers. Describe in the comment. |
| Q5_petrographic_structure_unnecessarily_masked | `none` / `minor` / `substantial` / `unsure` | Real thin-section content (minerals, chondrules, matrix, section edge) covered by the mask where there is no overlay. `minor` = a margin around a label or a small box; `substantial` = a visible part of the section that a petrologist would want to see. |
| Q6_mask_boundary_quality | `good` / `acceptable` / `poor` | `good` = the boxes fit the overlays with a small margin; `acceptable` = loose but harmless; `poor` = cuts through an overlay or is far too large. |
| Q7_processing_artifacts | `none` / `present` / `unsure` | Halos, shadows or outline remnants of glyphs or bars left at the edge of a box, a fill colour that makes a box stand out unusually strongly (the flat rectangles themselves are expected in every masked image and are not an artifact by themselves), JPEG blocking, black or white frames, stitching seams, cropped or rotated images. Describe in the comment. |
| free_comment | free text | Anything else, e.g. which characters remain visible. |
| reviewer_initials | text | Initials of the human reviewer. |
| review_date | YYYY-MM-DD | |

A separate file `Annotation_Audit_Results_AI.csv` holds an AI-assisted pass (Claude, Anthropic) with the same columns. It is
**not** a human review and must not be merged with or reported as one. Human results are recorded only from forms returned
by the reviewers.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(PROJ / "antarctic_meteorite_images-001.zip"))
    ap.add_argument("--masks", default=str(V7M / "masks"))
    ap.add_argument("--out", default=str(V9 / "Annotation_Validation"))
    ap.add_argument("--no-sheets", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    rs = out / "review_sheets"
    (rs / "pages").mkdir(parents=True, exist_ok=True)
    d = build_frame()
    rng = np.random.default_rng(SEED)
    main_s = draw_main(d, rng)
    supp = draw_supplement(d, main_s, rng)
    smp = pd.concat([main_s, supp], ignore_index=True)
    assert len(smp) == N_MAIN + N_SUPP and smp.idx.is_unique
    smp = smp.iloc[rng.permutation(len(smp))].reset_index(drop=True)  # random audit order (strata not grouped on the sheets)
    smp["audit_id"] = [f"A{k + 1:03d}" for k in range(len(smp))]
    cols = ["image_id", "meteorite_id", "sample_number", "fall_group_id", "coarse_label", "fine_label", "subset", "illumination",
            "acquisition", "width", "height", "image_size", "size_class", "file_extension", "naming_style", "naming_family", "batch",
            "v7_id_route", "v7_scale_route", "label_position", "label_colour", "label_rel_x", "label_rel_y", "v7_mask_fraction",
            "mask_area_bin", "season_year", "season_bin", "stratum", "fall_disjoint_seed0", "fall_disjoint_seed1", "fall_disjoint_seed2"]
    A = pd.concat([smp[["audit_id"]], d.loc[smp.idx, cols].reset_index(drop=True),
                   smp[["sample_part", "N_stratum", "n_stratum", "design_weight", "selection_reason"]]], axis=1)
    A["sheet_file"] = [f"review_sheets/Annotation_Audit_Sheets_A{50 * (k // 50) + 1:03d}-A{50 * (k // 50) + 50:03d}.pdf" for k in range(len(A))]
    A["sheet_page"] = [k % 50 + 1 for k in range(len(A))]
    A["page_image"] = [f"review_sheets/pages/{x}.jpg" for x in A.audit_id]
    imgs = Images(a.images)
    sha_i, sha_m = [], []
    for r in A.itertuples():
        sha_i.append(hashlib.sha256(imgs.raw(r.image_id)).hexdigest())
        sha_m.append(hashlib.sha256((Path(a.masks) / (Path(r.image_id).stem + ".png")).read_bytes()).hexdigest())
    A["image_sha256"], A["v7_mask_sha256"] = sha_i, sha_m
    A.to_csv(out / "Annotation_Audit_Manifest.csv", index=False)
    # strata table (population vs sample)
    rows = []
    for col in ["stratum", "coarse_label", "illumination", "acquisition", "v7_id_route", "label_colour", "label_position", "size_class",
                "mask_area_bin", "season_bin", "file_extension"]:
        pop = d[col].value_counts()
        s1 = A.loc[A.sample_part.str.startswith("1"), col].value_counts()
        s2 = A.loc[A.sample_part.str.startswith("2"), col].value_counts()
        for v in pop.index:
            rows.append({"factor": col, "level": v, "population_images": int(pop[v]), "sample_part1": int(s1.get(v, 0)),
                         "sample_part2": int(s2.get(v, 0)), "sample_total": int(s1.get(v, 0) + s2.get(v, 0))})
    for col in ["fine_label", "fall_group_id", "image_size", "naming_family", "batch", "season_year"]:
        rows.append({"factor": col, "level": "(distinct levels)", "population_images": int(d[col].nunique()),
                     "sample_part1": int(A.loc[A.sample_part.str.startswith("1"), col].nunique()),
                     "sample_part2": int(A.loc[A.sample_part.str.startswith("2"), col].nunique()), "sample_total": int(A[col].nunique())})
    pd.DataFrame(rows).to_csv(out / "Annotation_Audit_Strata.csv", index=False)
    form = pd.DataFrame({c: "" for c in FORM_COLS}, index=range(len(A)))
    form["audit_id"], form["image_id"] = A.audit_id, A.image_id
    form["sheet_file"], form["sheet_page"], form["expected_meteorite_number"] = A.sheet_file, A.sheet_page, A.sample_number
    form.to_csv(out / "Annotation_Audit_Form_template.csv", index=False)
    (out / "Annotation_Audit_Form_codebook.md").write_text(CODEBOOK)
    print(f"sample {len(A)}: part 1 {int(A.sample_part.str.startswith('1').sum())}, part 2 {int(A.sample_part.str.startswith('2').sum())}; "
          f"falls {A.fall_group_id.nunique()}, types {A.fine_label.nunique()}, batches {A.batch.nunique()}")
    if a.no_sheets:
        return
    from PIL import Image
    vol = []
    for k, r in enumerate(A.itertuples()):
        img = imgs.read(r.image_id)
        m = cv2.imread(str(Path(a.masks) / (Path(r.image_id).stem + ".png")), cv2.IMREAD_GRAYSCALE)
        P = page(r, img, m)
        cv2.imwrite(str(rs / "pages" / f"{r.audit_id}.jpg"), P, [cv2.IMWRITE_JPEG_QUALITY, 85])
        vol.append(Image.fromarray(cv2.cvtColor(P, cv2.COLOR_BGR2RGB)))
        if len(vol) == 50 or k == len(A) - 1:
            vol[0].save(out / r.sheet_file, save_all=True, append_images=vol[1:], resolution=150.0, quality=85)
            vol = []
    print("sheets written to", rs)


if __name__ == "__main__":
    main()
