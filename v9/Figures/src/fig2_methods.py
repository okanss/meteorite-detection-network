"""Fig. 2 (v9): study design and methods, as a diagram.

Every count is read from the v9 audit, mask and split files; nothing here depends on a test result.
Run: python3 fig2_methods.py   ->  ../Fig2_methods.pdf and ../Fig2_methods.png
"""
import json
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

SRC = Path(__file__).resolve().parent; FIG = SRC.parent; V9 = FIG.parent; ROOT = V9.parent
SPL = V9 / "Experiments/splits_v9"; MASKS = V9 / "Annotation_Validation/Corrected_Annotation_Masks"
EXAMPLE = ROOT / "v7/Figures/src/LEW87006ppl.jpg"          # same bytes as the dataset file (checked by SHA-256)

BLUE, ORANGE, GRAY, LIGHT, INK, INK2 = "#257de0", "#f47230", "#8a8a8a", "#d9d9d9", "#191919", "#555555"   # v7/v8 figure palette
TRAIN, TEST, FB, FG = "#c9dcf6", ORANGE, "#f4f7fb", "#f6f6f6"
MM = 1 / 25.4
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"], "font.size": 7, "text.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42})


def n(x):
    return f"{int(round(x)):,}"


# ---------------------------------------------------------------- numbers from files
flow = pd.read_csv(V9 / "Dataset_Audit/Dataset_Flow.csv")


def row(prefix):
    r = flow[flow.step.str.startswith(prefix)]
    assert len(r) == 1, prefix
    return r.iloc[0]


rec = row("NASA database records"); snap = re.search(r"snapshot ([^)]+)\)", rec.step).group(1)
ts = row("distinct image files"); bench = row("benchmark files in the new splits"); b32 = row("files of the 32 types")
msum = json.loads((MASKS / "Corrected_Mask_Summary.json").read_text())
n_audit = len(pd.read_csv(V9 / "Annotation_Validation/Annotation_Audit_Manifest.csv"))
rep = json.loads((SPL / "v9_splits_report.json").read_text()); ex = rep["exposure"]; ex["test_falls"] = pd.read_csv(SPL / "exposure_C1.csv", dtype=str, keep_default_na=False).query("split == 'test'").group_id.nunique();   # the report counts falls before 4 images were dropped (118); see V9_Protocol.md, corrections
div = pd.DataFrame(rep["diversity"])
newrec = pd.read_csv(V9 / "Independent_Evaluation/New_Records_Candidates.csv")
lc = sorted(SPL.glob("lc_*.csv")); fracs = sorted({int(re.search(r"_f(\d+)", p.stem).group(1)) for p in lc})
n_cv = len(list(SPL.glob("cv5_fold*.csv"))); n_exp = len(list(SPL.glob("exposure_C*.csv"))); n_div = len(list(SPL.glob("div_*.csv")))
SEEDS, FALL_SPLITS, MET_SPLITS = 3, 3, 3                                                     # V9_Protocol.md, blocks B1-B3
assert msum["images"] == ts.images and bench.images == 5894 and n_exp == 3
runs = {"B1": 2 * FALL_SPLITS * SEEDS, "B2": 2 * (1 + MET_SPLITS) + FALL_SPLITS, "B3": n_exp * SEEDS, "B4": 2 * n_cv, "B5": len(lc), "B6": n_div, "B7": FALL_SPLITS}
div_img = f"{n(div.training_images.min())}–{n(div.training_images.max())}"
divA = div[div.strategy.str.startswith("A")].training_falls; divB = div[div.strategy.str.startswith("B")].training_falls
base = pd.read_csv(ROOT / "v7/Experiments/splits/pairing_min50_seed0.csv")
n_groups, n_types = base.coarse_label.nunique(), base.fine_label.nunique()
assert (len(base), base.meteorite_id.nunique(), base.group_id.nunique()) == (bench.images, bench.meteorites, bench.recorded_falls)


# ---------------------------------------------------------------- canvas and helpers
W, H = 180, 172
fig = plt.figure(figsize=(W * MM, H * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(x, y, w, h, title, sub="", ec=GRAY, fc=FG, fs=6.8, sfs=6.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=.7))
    ax.text(x + w / 2, y + h - 4.0, title, ha="center", va="center", fontsize=fs, fontweight="bold")
    if sub:
        ax.text(x + w / 2, y + h - 6.9, sub, ha="center", va="top", fontsize=sfs, color=INK2, linespacing=1.35)


def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=.8, color=INK2, mutation_scale=7, shrinkA=0, shrinkB=0))


def head(y, letter, text):
    ax.text(3, y, letter, fontsize=9, fontweight="bold", va="center"); ax.text(7.5, y, text, fontsize=7.5, va="center")


def rule(y):
    ax.plot([3, W - 3], [y, y], color=LIGHT, lw=.5)


def tile(x, y, kind, s=2.6):
    fc = {"tr": TRAIN, "te": TEST, "no": "white"}[kind]
    ax.add_patch(Rectangle((x, y), s, s * 1.15, fc=fc, ec=GRAY if kind == "no" else "white", lw=.35))


def fall(x, y, mets, s=2.6, gap=.25, mgap=.9, pad=.6):
    """Draw one recorded fall (dashed box) holding meteorites given as lists of tile kinds; returns its width."""
    cx = x + pad
    for m in mets:
        for k in m:
            tile(cx, y + pad, k, s); cx += s + gap
        cx += mgap - gap
    w = cx - x - mgap + pad
    ax.add_patch(Rectangle((x, y), w, s * 1.15 + 2 * pad, fc="none", ec=GRAY, lw=.5, ls=(0, (3, 2))))
    return w


# ---------------------------------------------------------------- a. data and images
head(168, "a", "Data and image preparation")
img = np.array(Image.open(EXAMPLE).convert("RGB")); m = np.array(Image.open(MASKS / "masks" / f"{EXAMPLE.stem}.png"))
keep = m == 0; masked = img.copy(); masked[~keep] = np.median(img[keep], axis=0).astype(np.uint8)    # as v9_variants.py (mask444)
tw = 26.0; th = tw * img.shape[0] / img.shape[1]; by = 158.4 - th; bh = th; mid = by + bh / 2
box(3, by, 30, bh, "NASA catalog", f"{n(rec.images)} records\n(snapshot {snap})")
arrow(33.4, mid, 36.6, mid)
box(37, by, 33, bh, "Thin-section images", f"{n(ts.images)} images\n{n(ts.meteorites)} meteorites\n{n(ts.recorded_falls)} recorded falls")
arrow(70.4, mid, 73.6, mid)
box(74, by, 42, bh, "Benchmark", f"{n_types} types with ≥ 50 images, {n_groups} groups\n{n(bench.images)} images\n{n(bench.meteorites)} meteorites\n{n(bench.recorded_falls)} recorded falls")
arrow(116.4, mid, 120.6, mid)
for k, (im, title, sub, ec) in enumerate(((img, "Labels visible", "reference and controls", GRAY), (masked, "Labels covered", "all principal experiments", BLUE))):
    tx = 121 + k * (tw + 4)
    ia = fig.add_axes([tx / W, by / H, tw / W, th / H]); ia.imshow(im); ia.set_xticks([]); ia.set_yticks([])
    for sp in ia.spines.values():
        sp.set_edgecolor(ec); sp.set_linewidth(1.1 if ec == BLUE else .6)
    ax.text(tx + tw / 2, 162.6, title, ha="center", va="center", fontsize=6.6, fontweight="bold", color=BLUE if ec == BLUE else INK)
    ax.text(tx + tw / 2, 160.0, sub, ha="center", va="center", fontsize=5.8, color=INK2)
ax.text(3, 133.6, f"Masks revised after a {n_audit}-image audit: {n(msum['changed'])} of {n(msum['images'])} extended to cover missed numbers and scale bars; "
        "covered areas take the median color of the image (no inpainting).", fontsize=6.0, color=INK2, va="center")
ax.text(3, 130.6, "Both versions are re-encoded the same way (JPEG quality 95, full color resolution, 4:4:4). Example: LEW 87006, plane-polarized light.",
        fontsize=6.0, color=INK2, va="center")
rule(127.6)

# ---------------------------------------------------------------- b. splits and controlled exposure
head(124, "b", "How the images are divided (recorded fall = catalog pairing group)")
for k, (t, sub, pat) in enumerate((("Image-level (reference)", "a meteorite's images on both sides", [[["tr", "te", "tr"], ["tr", "tr"]], [["te", "tr"]]]),
                                   ("Meteorite-disjoint", "a fall can be on both sides", [[["tr", "tr", "tr"], ["te", "te"]], [["tr", "tr"]]]),
                                   ("Fall-disjoint (principal)", "a whole fall on one side", [[["te", "te", "te"], ["te", "te"]], [["tr", "tr"]]]))):
    x = 7.5 + k * 37; ax.text(x, 118.4, t, fontsize=6.6, fontweight="bold", color=BLUE if k == 2 else INK); ax.text(x, 115.6, sub, fontsize=5.8, color=INK2); xx = x
    for f in pat:
        xx += fall(xx, 105.6, f) + 1.6
ly = 94.8
for x, kind, lab in ((7.5, "tr", "training image"), (30, "te", "test image"), (49, "no", "not used")):
    tile(x, ly - 1.5, kind); ax.text(x + 3.6, ly, lab, fontsize=6.0, va="center")
ax.add_patch(Rectangle((65, ly - 1.6), 5, 3.2, fc="none", ec=GRAY, lw=.5, ls=(0, (3, 2)))); ax.text(71.4, ly, "one recorded fall; gaps separate its meteorites", fontsize=6.0, va="center")
ax.plot([119.5, 119.5], [90.5, 120], color=LIGHT, lw=.5)
ax.text(123, 118.4, "Controlled exposure", fontsize=6.6, fontweight="bold"); ax.text(146, 115.6, "training includes", fontsize=5.8, color=INK2)
for k, (lab, sub, pat) in enumerate((("C1", "the meteorite and its fall", [["te", "tr", "tr"], ["tr", "tr"]]),
                                     ("C2", "its fall only", [["te", "no", "no"], ["tr", "tr"]]),
                                     ("C3", "neither", [["te", "no", "no"], ["no", "no"]]))):
    yy = 109.4 - k * 5.0
    ax.text(123, yy + 1.87, lab, fontsize=6.4, fontweight="bold", va="center"); fall(129.5, yy, pat, s=2.2)
    ax.text(146, yy + 1.87, sub, fontsize=5.9, color=INK2, va="center")
ax.text(123, ly, f"Common test set: {n(ex['test_images'])} images, {n(ex['test_meteorites'])} meteorites, {n(ex['test_falls'])} falls", fontsize=5.8, color=INK2, va="center")
ax.text(123, ly - 2.9, f"Training sets: {n(ex['training_images_per_condition'])} images each, same type mix", fontsize=5.8, color=INK2, va="center")
rule(88.8)

# ---------------------------------------------------------------- c. experiments
head(85.4, "c", "Experiments with the revised masks: Swin on the whole image, unless stated")
cols = (5, 52, 117, 138, 177)
hy = 80.6
for x, t, ha in zip(cols, ("Experiment", "Training and test data", "Images", "Models", "Runs"), ("left", "left", "left", "left", "right")):
    ax.text(x, hy, t, fontsize=6.1, fontweight="bold", color=INK2, ha=ha, va="center")
ax.plot([3, W - 3], [hy - 2.0, hy - 2.0], color=GRAY, lw=.5)
rows = [
    ("Principal benchmark", "fall-disjoint splits 1–3", "m", "Swin, balanced Swin; 3 seeds", n(runs["B1"])),
    ("Split type and labels", "image-level; meteorite-disjoint 1–3; fall-disjoint 1–3", "vm", "Swin", f"{runs['B2']} + {FALL_SPLITS}*"),
    ("Controlled exposure (C1–C3)", "one common test set; matched training sets (b)", "m", "Swin; 3 seeds", n(runs["B3"])),
    ("Grouped 5-fold cross-validation", "folds of recorded falls; every fall tested once", "m", "Swin, balanced Swin", n(runs["B4"])),
    ("Learning curves", f"{', '.join(str(f) for f in fracs)} and 100% of each type's training falls", "m", "Swin", f"{runs['B5']} + {FALL_SPLITS}*"),
    ("Sample diversity", f"equal image budgets ({div_img}): {divA.min()}–{divA.max()} or {divB.min()} training falls", "m", "Swin", n(runs["B6"])),
    ("Foundation-model baseline", "fall-disjoint splits 1–3", "m", "DINOv2, frozen; linear or MLP head", n(runs["B7"])),
    ("Added after March 2026", f"{newrec.meteorite_id.nunique()} new meteorites, {len(newrec)} images; scored once", "m", "principal models (seed 42)", "–"),
]
ry = hy - 5.6
for i, (e, d, v, mo, r) in enumerate(rows):
    yy = ry - i * 5.0
    if i % 2 == 0:
        ax.add_patch(Rectangle((3, yy - 2.45), W - 6, 4.9, fc="#f7f9fc", ec="none", zorder=0))
    ax.text(cols[0], yy, e, fontsize=6.2, va="center", fontweight="bold" if i == 0 else "normal")
    ax.text(cols[1], yy, d, fontsize=6.0, va="center", color=INK2)
    cx = cols[2]
    for ch in v:
        lab, ec, fc = ("visible", GRAY, FG) if ch == "v" else ("covered", BLUE, FB)
        ax.add_patch(FancyBboxPatch((cx, yy - 1.5), 9.2, 3.0, boxstyle="round,pad=0,rounding_size=.8", fc=fc, ec=ec, lw=.5))
        ax.text(cx + 4.6, yy, lab, fontsize=5.4, ha="center", va="center", color=BLUE if ch == "m" else INK2)
        cx += 10.0
    ax.text(cols[3], yy, mo, fontsize=6.0, va="center", color=INK2)
    ax.text(cols[4], yy, r, fontsize=6.2, va="center", ha="right")
fy = ry - len(rows) * 5.0 + 0.8
ax.text(5, fy, "* runs reused from the principal benchmark (seed 42). Epoch, head, abstention threshold and temperature are chosen on validation images;",
        fontsize=5.8, color=INK2, va="center")
ax.text(5, fy - 2.8, "each test set is scored once. The protocol was fixed before the first run. The vision–language models were trained earlier and are not listed (Methods).",
        fontsize=5.8, color=INK2, va="center")
rule(fy - 5.6)

# ---------------------------------------------------------------- d. evaluation
y0 = fy - 9.0; head(y0, "d", "Evaluation units and statistics")
units = (("Image", "each image counts once", None),
         ("Meteorite", "mean probability over its\nimages; each meteorite once", ["1", "1", "1"]),
         ("Fall-balanced", "weight 1 / meteorites in its\nfall; each fall counts once", ["½", "½", "1"]))
uy = y0 - 13.6; s, gap, mg, pad = 2.6, .25, .9, .6
for k, (t, sub, wts) in enumerate(units):
    x = 7.5 + k * 32
    ax.text(x, y0 - 4.6, t, fontsize=6.6, fontweight="bold", color=BLUE if k == 2 else INK)
    w1 = fall(x, uy, [["te", "te", "te"], ["te"]]); x2 = x + w1 + 1.6; fall(x2, uy, [["te", "te"]])
    if wts is None:                                           # weight under every image
        xs = [x + pad + i * (s + gap) for i in range(3)] + [x + pad + 3 * (s + gap) + mg - gap] + [x2 + pad + i * (s + gap) for i in range(2)]
        for xx in xs:
            ax.text(xx + s / 2, uy - 1.7, "1", fontsize=5.6, ha="center", va="center", color=INK2)
    else:                                                     # weight under every meteorite
        cs = (x + pad + (3 * s + 2 * gap) / 2, x + pad + 3 * (s + gap) + mg - gap + s / 2, x2 + pad + (2 * s + gap) / 2)
        for cx, wt in zip(cs, wts):
            ax.text(cx, uy - 1.7, wt, fontsize=5.8, ha="center", va="center", color=INK2)
    ax.text(x, uy - 3.9, sub, fontsize=5.8, color=INK2, va="top", linespacing=1.35)
ax.plot([103, 103], [2.5, y0 - 2.5], color=LIGHT, lw=.5)
stats = (("Intervals", "95%, from 10,000 bootstrap resamples of recorded falls"),
         ("Comparisons", "paired on the same resamples; fall-level permutation\ntest; Holm correction within each family"),
         ("Abstention", "no answer below a confidence threshold;\naccuracy–coverage and risk–coverage curves"),
         ("Calibration", "temperature scaling fitted on validation images"))
sy = y0 - 3.6
for t, d in stats:
    ax.text(106, sy, t, fontsize=6.2, fontweight="bold", va="top"); ax.text(124, sy, d, fontsize=5.8, color=INK2, va="top", linespacing=1.35)
    sy -= 2.6 * (d.count("\n") + 1) + 1.3

fig.savefig(FIG / "Fig2_methods.pdf"); fig.savefig(FIG / "Fig2_methods.png", dpi=400); print("saved", FIG / "Fig2_methods.png")
print({"records": rec.images, "ts": (ts.images, ts.meteorites, ts.recorded_falls), "bench": (bench.images, bench.meteorites, bench.recorded_falls), "runs": runs, "div": (div_img, list(divA), list(divB)), "bottom_of_d": round(sy, 1)})
