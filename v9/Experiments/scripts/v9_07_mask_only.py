#!/usr/bin/env python3
"""v9: mask-only shortcut test. How much of the type (and group) can a classifier learn from the annotation MASK and the FILE
alone, without any thin-section pixel?

Features (no image content):
  mask geometry (from the binary mask only)
    mask_fraction; number of boxes (connected components); for the 6 largest boxes: relative x0, y0, x1, y1, width, height, area,
    aspect; bounding box of the union; fraction of mask in the top 18 % / bottom 30 % / left / right half; mask touches each
    image border; a 16 x 12 occupancy grid of the mask (share of each cell covered).
  file properties
    width, height, aspect, pixel count, log size, file extension and its case, JPEG quality estimate (luminance quantisation
    table), chroma subsampling, progressive flag, file size in bytes per pixel, and uniform frame strips at the image borders
    (black or white columns/rows; the only pixel-derived feature, a property of the acquisition set-up, not of the section).
Feature sets: mask, file, mask+file.

Protocol (the v7/v8 fall-disjoint protocol): the 32-type benchmark subset ('min50'), fall-disjoint splits 1-3
(Split_Manifest.csv columns fall_disjoint_seed0/1/2). Models are trained on the training falls, chosen on the validation falls
(by type macro-F1 per image; for groups by group macro-F1), refit on the training falls only, and scored ONCE on the test falls.
Candidates: multinomial logistic regression (standardised features, C in {0.01, 0.1, 1, 10}) and histogram gradient boosting
(learning rate 0.1, max leaf nodes 15/31, 100 iterations, early stopping off). Group = coarse_label, trained as its own
target. Both v7 masks and v9 corrected masks are tested.
Units: image and meteorite (mean of the image probabilities per meteorite), as in v7. Intervals: 95 %, 2,000 bootstrap resamples of
test falls (numpy default_rng(0)).
Baselines in the same table: majority type/group of the training falls (computed here for each split), the metadata-only
classifier of v7 (v7/Experiments/shortcut_metadata.csv, B_fall_disjoint, split 1 only; it uses the meteorite number's area
code and season, image size and file-naming style) and the labels-only Swin (S_E7_annot_B0 in v7/Experiment_Results.csv,
split 1: the Swin trained on images in which everything except the annotation boxes is filled).

    python3 v9_07_mask_only.py --images <extracted image folder>
Writes v9/Annotation_Validation/Mask_Only_Classification_Results.csv and Mask_Only_Features.csv.gz.
"""
from __future__ import annotations

import argparse
import io
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
V9 = HERE.parents[1]
PROJ = V9.parent
V7 = PROJ / "v7"
OUTD = V9 / "Annotation_Validation"
MASKS = {"v7": V7 / "Experiments/annotation_masks_final/masks", "v9_corrected": OUTD / "Corrected_Annotation_Masks/masks"}
SPLITS = ["fall_disjoint_seed0", "fall_disjoint_seed1", "fall_disjoint_seed2"]
CFG = {}


def jpeg_props(path: Path):
    try:
        im = Image.open(path)
        q = getattr(im, "quantization", None) or {}
        lum = np.array(q.get(0, [0] * 64), float)
        # quality estimate from the mean of the luminance table relative to the IJG standard table at quality 50
        std = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51,
                        87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101,
                        72, 92, 95, 98, 112, 100, 103, 99], float)
        s = 100.0 * lum.mean() / std.mean() if lum.size == 64 and lum.mean() > 0 else np.nan
        qual = (200 - s) / 2 if s <= 100 else 5000 / s if s > 0 else np.nan
        sub = {(1, 1): 0, (2, 1): 1, (2, 2): 2}.get(tuple(im.layer[0][1:3]) if hasattr(im, "layer") and im.layer else (0, 0), 3)
        prog = int(bool(im.info.get("progressive") or im.info.get("progression")))
        return float(qual), sub, prog
    except Exception:
        return np.nan, 3, 0


def frame_strips(img: np.ndarray):
    """Width (as image fraction) of uniform black or white strips at each border."""
    H, W = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)
    out = []
    for arr in (g, g[:, ::-1], g.T, g.T[:, ::-1]):  # left, right, top, bottom
        n = 0
        for c in range(min(arr.shape[1] // 4, 200)):
            col = arr[:, c]
            if (col.max() <= 25 or col.min() >= 240) and col.std() <= 6:
                n += 1
            else:
                break
        out.append(n / arr.shape[1])
    return out


def mask_feats(m: np.ndarray):
    H, W = m.shape
    b = (m > 0).astype(np.uint8)
    f = {"mask_fraction": float(b.mean())}
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
    comps = sorted([st[i] for i in range(1, n)], key=lambda s: -s[4])
    f["n_boxes"] = len(comps)
    for k in range(6):
        if k < len(comps):
            x, y, w, h, a = comps[k]
            v = [x / W, y / H, (x + w) / W, (y + h) / H, w / W, h / H, a / (W * H), w / max(h, 1)]
        else:
            v = [-1, -1, -1, -1, 0, 0, 0, 0]
        for name, val in zip(["x0", "y0", "x1", "y1", "w", "h", "area", "aspect"], v):
            f[f"box{k}_{name}"] = float(val)
    ys, xs = np.nonzero(b)
    if len(xs):
        f.update({"union_x0": xs.min() / W, "union_x1": xs.max() / W, "union_y0": ys.min() / H, "union_y1": ys.max() / H})
    else:
        f.update({"union_x0": -1, "union_x1": -1, "union_y0": -1, "union_y1": -1})
    tot = max(1, b.sum())
    f["share_top18"] = b[: int(0.18 * H)].sum() / tot
    f["share_bottom30"] = b[int(0.70 * H):].sum() / tot
    f["share_left"] = b[:, : W // 2].sum() / tot
    f["touch_left"], f["touch_right"] = float(b[:, 0].any()), float(b[:, -1].any())
    f["touch_top"], f["touch_bottom"] = float(b[0].any()), float(b[-1].any())
    grid = cv2.resize(b.astype(np.float32), (16, 12), interpolation=cv2.INTER_AREA)
    for i, v in enumerate(grid.ravel()):
        f[f"grid_{i:03d}"] = float(v)
    return f


def work(image_id):
    cv2.setNumThreads(1)
    p = Path(CFG["images"]) / image_id
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    H, W = img.shape[:2]
    qual, sub, prog = jpeg_props(p)
    ext = image_id.rsplit(".", 1)[-1]
    fr = frame_strips(img)
    file_f = {"width": W, "height": H, "aspect": W / H, "log_pixels": float(np.log(W * H)), "ext_jpeg": float(ext.lower() == "jpeg"),
              "ext_upper": float(ext.isupper()), "jpeg_quality": qual, "chroma_subsampling": sub, "progressive": prog,
              "bytes_per_pixel": p.stat().st_size / (W * H), "frame_left": fr[0], "frame_right": fr[1], "frame_top": fr[2],
              "frame_bottom": fr[3]}
    out = {"image_id": image_id, **{f"file__{k}": v for k, v in file_f.items()}}
    for name, d in CFG["masks"].items():
        m = cv2.imread(str(Path(d) / (Path(image_id).stem + ".png")), cv2.IMREAD_GRAYSCALE)
        out.update({f"{name}__{k}": v for k, v in mask_feats(m).items()})
    return out


def init(cfg):
    CFG.update(cfg)


# ------------------------------------------------------------------------------------------------------------- models
def candidates(seed):
    for C in (0.01, 0.1, 1.0, 10.0):
        yield f"logreg C={C}", lambda C=C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
    for leaves in (15, 31):
        yield f"hgb lr=0.1 leaves={leaves} iter=100", lambda leaves=leaves: HistGradientBoostingClassifier(
            learning_rate=0.1, max_leaf_nodes=leaves, max_iter=100, early_stopping=False, random_state=seed)


def metrics(y, p, labels):
    return float((y == p).mean()), float(f1_score(y, p, labels=labels, average="macro", zero_division=0))


def per_meteorite(df, proba, classes, level):
    P = pd.DataFrame(proba, columns=classes)
    P["meteorite_id"] = df.meteorite_id.values
    mp = P.groupby("meteorite_id").mean()
    truth = df.groupby("meteorite_id")[level].first().loc[mp.index]
    falls = df.groupby("meteorite_id").fall_group_id.first().loc[mp.index]
    return truth.values, np.array(classes)[mp.values.argmax(1)], falls.values


def boot(y, p, falls, labels, B=2000):
    rng = np.random.default_rng(0)
    uf = np.unique(falls)
    idx = {f: np.nonzero(falls == f)[0] for f in uf}
    acc, f1 = [], []
    for _ in range(B):
        s = np.concatenate([idx[f] for f in rng.choice(uf, len(uf), replace=True)])
        a, b = metrics(y[s], p[s], labels)
        acc.append(a)
        f1.append(b)
    return np.percentile(acc, [2.5, 97.5]), np.percentile(f1, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    M = pd.read_csv(V7 / "Split_Manifest.csv", keep_default_na=False)
    M = M[(M.subset == "min50") & (M.excluded_reason == "")]
    fpath = OUTD / "Mask_Only_Features.csv.gz"
    if fpath.exists():
        F = pd.read_csv(fpath)
    else:
        with ProcessPoolExecutor(a.workers, initializer=init, initargs=({"images": a.images, "masks": {k: str(v) for k, v in MASKS.items()}},)) as ex:
            F = pd.DataFrame(list(ex.map(work, M.image_id.tolist(), chunksize=16)))
        F.to_csv(fpath, index=False, compression="gzip")
    D = M.merge(F, on="image_id")
    fcols = [c for c in F.columns if c.startswith("file__")]
    sets = {}
    for mk in MASKS:
        mcols = [c for c in F.columns if c.startswith(mk + "__")]
        sets[(mk, "mask")] = mcols
        sets[(mk, "mask+file")] = mcols + fcols
    sets[("none", "file")] = fcols
    rows = []
    for si, sp in enumerate(SPLITS):
        tr, va, te = D[D[sp] == "train"], D[D[sp] == "val"], D[D[sp] == "test"]
        for level, lname in (("fine_label", "type"), ("coarse_label", "group")):
            labels = sorted(te[level].unique())
            maj = tr[level].value_counts().idxmax()
            for unit in ("image", "meteorite"):
                if unit == "image":
                    y, p, fl = te[level].values, np.array([maj] * len(te)), te.fall_group_id.values
                else:
                    t = te.groupby("meteorite_id").agg(y=(level, "first"), f=("fall_group_id", "first"))
                    y, p, fl = t.y.values, np.array([maj] * len(t)), t.f.values
                acc, f1 = metrics(y, p, labels)
                ci_a, ci_f = boot(y, p, fl, labels)
                rows.append({"split": si + 1, "level": lname, "unit": unit, "masks": "", "features": "majority of training falls",
                             "model_chosen_on_validation": f"always '{maj}'", "val_macro_f1": np.nan, "accuracy": acc, "accuracy_low": ci_a[0],
                             "accuracy_high": ci_a[1], "macro_f1": f1, "macro_f1_low": ci_f[0], "macro_f1_high": ci_f[1], "n": len(y),
                             "source": "v9_07 (this script)"})
            for (mk, fs), cols in sets.items():
                Xtr, Xva, Xte = tr[cols].fillna(-1).values, va[cols].fillna(-1).values, te[cols].fillna(-1).values
                best = None
                vlabels = sorted(va[level].unique())
                for name, mk_model in candidates(si):
                    mdl = mk_model().fit(Xtr, tr[level].values)
                    vf1 = metrics(va[level].values, mdl.predict(Xva), vlabels)[1]
                    if best is None or vf1 > best[0]:
                        best = (vf1, name, mdl)
                vf1, name, mdl = best
                proba = mdl.predict_proba(Xte)
                classes = list(mdl.classes_)
                for unit in ("image", "meteorite"):
                    if unit == "image":
                        y, p, fl = te[level].values, np.array(classes)[proba.argmax(1)], te.fall_group_id.values
                    else:
                        y, p, fl = per_meteorite(te, proba, classes, level)
                    acc, f1 = metrics(y, p, labels)
                    ci_a, ci_f = boot(y, p, fl, labels)
                    rows.append({"split": si + 1, "level": lname, "unit": unit, "masks": mk if mk != "none" else "", "features": fs,
                                 "model_chosen_on_validation": name, "val_macro_f1": vf1, "accuracy": acc, "accuracy_low": ci_a[0],
                                 "accuracy_high": ci_a[1], "macro_f1": f1, "macro_f1_low": ci_f[0], "macro_f1_high": ci_f[1],
                                 "n": len(y), "source": "v9_07 (this script)"})
                print(sp, lname, mk, fs, name, round(vf1, 3), round(rows[-2]["accuracy"], 3), flush=True)
    # reference rows from v7 (split 1 only)
    sm = pd.read_csv(V7 / "Experiments/shortcut_metadata.csv")
    for r in sm[sm.protocol == "B_fall_disjoint"].itertuples():
        rows.append({"split": 1, "level": {"fine_label": "type", "coarse_label": "group"}[r.level], "unit": "image", "masks": "",
                     "features": f"v7 metadata-only: {r.features}", "model_chosen_on_validation": "logreg C=1 (v7, no validation choice)",
                     "val_macro_f1": np.nan, "accuracy": r.accuracy, "accuracy_low": np.nan, "accuracy_high": np.nan, "macro_f1": r.macro_f1,
                     "macro_f1_low": np.nan, "macro_f1_high": np.nan, "n": r.n_test, "source": "v7/Experiments/shortcut_metadata.csv"})
    er = pd.read_csv(V7 / "Experiment_Results.csv")
    for r in er[er.run == "S_E7_annot_B0"].itertuples():
        rows.append({"split": 1, "level": r.level, "unit": r.unit, "masks": "v7", "features": "labels-only Swin (S_E7_annot_B0; image pixels inside the v7 mask only)",
                     "model_chosen_on_validation": "v7 recipe", "val_macro_f1": np.nan, "accuracy": r.accuracy, "accuracy_low": r.accuracy_low,
                     "accuracy_high": r.accuracy_high, "macro_f1": r.macro_f1, "macro_f1_low": r.macro_f1_low, "macro_f1_high": r.macro_f1_high,
                     "n": r.n, "source": "v7/Experiment_Results.csv"})
    R = pd.DataFrame(rows)
    num = ["val_macro_f1", "accuracy", "accuracy_low", "accuracy_high", "macro_f1", "macro_f1_low", "macro_f1_high"]
    R[num] = R[num].astype(float).round(4)
    # three-split means of this script's rows
    g = R[R.source == "v9_07 (this script)"].groupby(["level", "unit", "masks", "features"], dropna=False)
    mean = g[["accuracy", "macro_f1"]].mean().round(4).reset_index()
    mean["split"] = "mean of 3"
    mean["source"] = "v9_07 (this script), mean of splits 1-3"
    R = pd.concat([R, mean], ignore_index=True)
    R.to_csv(OUTD / "Mask_Only_Classification_Results.csv", index=False)
    pd.set_option("display.width", 220)
    print(R[R.split.astype(str).isin(["1", "mean of 3"]) & (R.unit == "image")][["split", "level", "masks", "features", "accuracy", "macro_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
