#!/usr/bin/env python3
"""Analysis of the v9 GPU batch exactly as fixed in V9_Protocol.md (frozen 20 Dec 2026 21:10, before any v9 GPU result).
Reads the unpacked results zip (--runs = .../runs) and writes, per block:
  B1  v9_B1_Principal_Results.csv (per run, per split as the mean over seeds, three-split mean), v9_B1_Seed_Variability.csv
  B2  v9_B2_Matched_Preprocessing.csv
  B3  v9_B3_Controlled_Exposure.csv
  B4  v9_B4_CrossValidation.csv (pooled over the five folds; every fall tested once)
  B5  ../../Learning_Curves/Fall_Learning_Curve_Results.csv (+ fits of a + b*log(falls), descriptive, within the observed range)
  B6  v9_B6_Sample_Diversity.csv
  B7  v9_B7_DINOv2.csv
  B8  v9_B8_Timing.csv
  B9  ../../Independent_Evaluation/Final_Holdout_Results.csv (descriptive: meteorites classified after March 2026)
  v9_Statistical_Comparisons.csv: families S, M, E, D, F (Holm within family x unit x metric; unadjusted interval and P beside it)
Units and intervals as in Fall_Balanced_Evaluation.py (image, meteorite, fall-balanced meteorite; 10,000 bootstrap resamples of
recorded falls; one resample for all runs of a mean). A mean over seeds or splits is the mean of the per-run estimates.

    python3 v9_10_analysis.py --runs <results>/runs
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; V9 = HERE.parents[1]
_s = importlib.util.spec_from_file_location("fb", HERE / "Fall_Balanced_Evaluation.py"); fb = importlib.util.module_from_spec(_s); _s.loader.exec_module(fb)
ev, B, LEV, UNITS = fb.ev, fb.B, fb.LEV, fb.UNITS
OUT = V9 / "Statistical_Analysis"; LC = V9 / "Learning_Curves"; IE = V9 / "Independent_Evaluation"
SEEDS, SPL = (42, 43, 44), (1, 2, 3)
M_ = pd.read_csv(fb.V7 / "Split_Manifest.csv", dtype=str, keep_default_na=False)


def present(D, runs):
    return all((D.runs / r / "test_predictions.csv").exists() or r in D.files for r in runs)


def row_of(D, runs, lev, unit, **keys):
    d, parts = fb.dist(D, runs, lev, unit); r = {**keys, "level": LEV[lev], "unit": unit, "runs": len(runs)}
    for k in fb.METRICS:
        lo, hi = ev.ci(d[k][1]); r.update({k: d[k][0], f"{k}_low": lo, f"{k}_high": hi})
    if len(runs) > 1:
        r["per_run_accuracy"] = " / ".join(f"{x:.4f}" for x in d["accuracy"][2])
    r["n_per_run"] = len(parts[0]); return r


def compare(D, fam, text, xr, yr, levs=("fine", "coarse"), paired=True):
    out = []
    for lev in levs:
        for unit in UNITS:
            (dx, _), (dy, _) = fb.dist(D, xr, lev, unit), fb.dist(D, yr, lev, unit)
            for k in ("accuracy", "macro_f1"):
                d = dx[k][1] - dy[k][1]; lo, hi = ev.ci(d)
                out.append({"family": fam, "comparison": text, "paired": paired, "level": LEV[lev], "unit": unit, "metric": k, "first": dx[k][0], "second": dy[k][0],
                            "difference": dx[k][0] - dy[k][0], "low_unadjusted": lo, "high_unadjusted": hi, "p_unadjusted": float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 2 / B)),
                            "runs_first": len(xr), "runs_second": len(yr)})
    return out


def pooled(D, runs, lev, unit):
    """one table over runs that test disjoint falls (5-fold cross-validation); bootstrap of falls over the pooled table"""
    t = pd.concat([fb.table(D, r, lev, unit) for r in runs], ignore_index=True); falls = sorted(set(t.fall)); ix = {f: i for i, f in enumerate(falls)}; n = len(falls)
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B).astype(float); labels = sorted(set(t.true)); A, T, Q = fb.wcounts(t, ix, labels)
    pt, ds = fb.scores(A.sum(0), T.sum(0), Q.sum(0)), fb.scores(W @ A, W @ T, W @ Q); return pt, ds, len(t), n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); a = ap.parse_args(); R = Path(a.runs)
    dino = {f"B7_dino_s{s}": R / f"B7_dino_s{s}" / "test_probs.npz" for s in SPL}
    D = fb.v803.Data8(R, fb.V7, {k: v for k, v in dino.items() if v.exists()}); comps, notes = [], []
    # ---------------------------------------------------------------- B1
    B1 = {cfg: {s: [f"B1_{cfg}_s{s}_seed{x}" for x in SEEDS] for s in SPL} for cfg in ("swin", "bal")}
    if all(present(D, B1[c][s]) for c in B1 for s in SPL):
        rows, var = [], []
        for cfg in B1:
            for lev in ("fine", "coarse"):
                for unit in UNITS:
                    for s in SPL:
                        for r in B1[cfg][s]: rows.append(row_of(D, [r], lev, unit, block="B1", model=cfg, split=s, seed=r.split("seed")[1], summary="run"))
                        rows.append(row_of(D, B1[cfg][s], lev, unit, block="B1", model=cfg, split=s, seed="mean of 3", summary="split, mean over seeds"))
                    rows.append(row_of(D, sum(B1[cfg].values(), []), lev, unit, block="B1", model=cfg, split="mean of 3", seed="mean of 3", summary="three-split mean"))
        T1 = pd.DataFrame(rows); T1.round(7).to_csv(OUT / "v9_B1_Principal_Results.csv", index=False)
        run = T1[T1.summary == "run"]
        for (m, lev, unit), g in run.groupby(["model", "level", "unit"]):
            for k in ("accuracy", "macro_f1"):
                per_split_sd = g.groupby("split")[k].std(ddof=1); split_means = g.groupby("split")[k].mean()
                var.append({"model": m, "level": lev, "unit": unit, "metric": k, "sd_over_seeds_mean_within_split": per_split_sd.mean(), "sd_over_seeds_max": per_split_sd.max(),
                            "sd_over_split_means": split_means.std(ddof=1), "range_all_runs": g[k].max() - g[k].min()})
        pd.DataFrame(var).round(7).to_csv(OUT / "v9_B1_Seed_Variability.csv", index=False)
        comps += compare(D, "S balanced - Swin (B1)", "balanced Swin - Swin, mean of 3 splits x 3 seeds", sum(B1["bal"].values(), []), sum(B1["swin"].values(), []))
    else:
        notes.append("B1 incomplete")
    # ---------------------------------------------------------------- B2
    V = {"image-level": {"orig444": ["B2_imagelevel_orig444"], "mask444": ["B2_imagelevel_mask444"]},
         "meteorite-disjoint": {v: [f"B2_metdisj_s{s}_{v}" for s in SPL] for v in ("orig444", "mask444")},
         "fall-disjoint": {"orig444": [f"B2_falldisj_s{s}_orig444" for s in SPL], "mask444": [f"B1_swin_s{s}_seed42" for s in SPL]}}
    if all(present(D, x) for d in V.values() for x in d.values()):
        rows = [row_of(D, runs, lev, unit, block="B2", split_type=st_, images=v) for st_, d in V.items() for v, runs in d.items() for lev in ("fine", "coarse") for unit in UNITS]
        pd.DataFrame(rows).round(7).to_csv(OUT / "v9_B2_Matched_Preprocessing.csv", index=False)
        for st_, d in V.items():
            comps += compare(D, "M matched preprocessing (B2)", f"{st_}: labels covered - labels visible", d["mask444"], d["orig444"])
        for v in ("orig444", "mask444"):
            for x, y in (("image-level", "fall-disjoint"), ("meteorite-disjoint", "fall-disjoint"), ("image-level", "meteorite-disjoint")):
                comps += compare(D, "M matched preprocessing (B2)", f"{v}: {x} - {y} (different test sets)", V[x][v], V[y][v], paired=False)
    else:
        notes.append("B2 incomplete")
    # ---------------------------------------------------------------- B3
    C = {c: [f"B3_C{c}_seed{x}" for x in SEEDS] for c in (1, 2, 3)}
    if all(present(D, C[c]) for c in C):
        rows = [row_of(D, C[c], lev, unit, block="B3", condition=f"C{c}") for c in C for lev in ("fine", "coarse") for unit in UNITS]
        pd.DataFrame(rows).round(7).to_csv(OUT / "v9_B3_Controlled_Exposure.csv", index=False)
        for x, y, t in ((1, 3, "C1 same meteorite in training - C3 neither"), (2, 3, "C2 same fall, other meteorite - C3 neither"), (1, 2, "C1 - C2")):
            comps += compare(D, "E controlled exposure (B3)", t, C[x], C[y])
    else:
        notes.append("B3 incomplete")
    # ---------------------------------------------------------------- B4
    CV = {cfg: [f"B4_cv5_fold{k}_{cfg}" for k in range(5)] for cfg in ("swin", "bal")}
    if all(present(D, CV[c]) for c in CV):
        rows = []
        for cfg, runs in CV.items():
            for lev in ("fine", "coarse"):
                for unit in UNITS:
                    pt, ds, n, nf = pooled(D, runs, lev, unit); r = {"block": "B4", "model": cfg, "level": LEV[lev], "unit": unit, "n": n, "falls": nf}
                    for k in fb.METRICS:
                        lo, hi = ev.ci(ds[k]); r.update({k: float(pt[k]), f"{k}_low": lo, f"{k}_high": hi})
                    rows.append(r)
        pd.DataFrame(rows).round(7).to_csv(OUT / "v9_B4_CrossValidation.csv", index=False)
    else:
        notes.append("B4 incomplete")
    # ---------------------------------------------------------------- B5
    sub = pd.read_csv(LC / "Training_Fall_Subsets/Training_Fall_Subsets_Summary.csv"); rows = []
    for s in SPL:
        spl = pd.read_csv(fb.V7 / f"Experiments/splits/pairing_min50_seed{s-1}.csv", dtype=str, keep_default_na=False); tr = spl[spl.split == "train"]
        rare = set(tr.groupby("fine_label").group_id.nunique().loc[lambda x: x < 10].index)
        runs = [(f"B5_lc_s{s}_d{r.draw}_f{int(r.fraction*100):03d}", r.fraction, r.draw, r.training_falls, r.training_images) for r in sub[sub.split == s].itertuples()]
        runs.append((f"B1_swin_s{s}_seed42", 1.0, "all", tr.group_id.nunique(), len(tr)))
        for name, frac, draw, nf, ni in runs:
            if not present(D, [name]): notes.append(f"B5 missing {name}"); continue
            r = {"split": s, "draw": draw, "fraction_of_training_falls": frac, "training_falls": nf, "training_images": ni, "run": name}
            for lev in ("fine", "coarse"):
                for unit in UNITS:
                    d, _ = fb.dist(D, [name], lev, unit)
                    for k in ("accuracy", "macro_f1"):
                        lo, hi = ev.ci(d[k][1]); r[f"{LEV[lev]}_{k}_{unit.replace(' ', '_')}"] = d[k][0]; r[f"{LEV[lev]}_{k}_{unit.replace(' ', '_')}_low"] = lo; r[f"{LEV[lev]}_{k}_{unit.replace(' ', '_')}_high"] = hi
            p, _ = D.pred(name); q = p[p.true_fine.isin(rare)]; r["recall_types_under_10_training_falls_image"] = float((q.pred_fine == q.true_fine).mean()) if len(q) else np.nan; r["rare_types"] = len(rare)
            rows.append(r)
    if rows:
        L = pd.DataFrame(rows); L.round(7).to_csv(LC / "Fall_Learning_Curve_Results.csv", index=False); fits = []
        for col in ("type_accuracy_image", "type_accuracy_meteorite", "type_macro_f1_meteorite", "group_accuracy_meteorite", "type_accuracy_fall-balanced_meteorite"):
            if col in L:
                x, y = np.log(L.training_falls.astype(float)), L[col]; b, a_ = np.polyfit(x, y, 1); fits.append({"metric": col, "a": a_, "b_per_log_fall": b, "points": len(L), "falls_min": int(L.training_falls.min()), "falls_max": int(L.training_falls.max()),
                                                                                                   "note": "descriptive fit within the observed range only"})
        pd.DataFrame(fits).round(7).to_csv(LC / "Fall_Learning_Curve_Fits.csv", index=False)
    # ---------------------------------------------------------------- B6
    A6 = [f"B6_div_A_fewer_falls_d{d}" for d in range(3)]; B6 = [f"B6_div_B_more_falls_d{d}" for d in range(3)]
    if present(D, A6 + B6):
        rows = [row_of(D, runs, lev, unit, block="B6", arm=arm) for arm, runs in (("A fewer falls, all images", A6), ("B more falls, fewer images each", B6)) for lev in ("fine", "coarse") for unit in UNITS]
        pd.DataFrame(rows).round(7).to_csv(OUT / "v9_B6_Sample_Diversity.csv", index=False); comps += compare(D, "D sample diversity (B6)", "B more falls - A fewer falls (same images budget)", B6, A6)
    else:
        notes.append("B6 incomplete")
    # ---------------------------------------------------------------- B7
    if all(v.exists() for v in dino.values()) and present(D, [f"B1_swin_s{s}_seed42" for s in SPL]):
        rows = [row_of(D, list(dino), lev, unit, block="B7", model="DINOv2 (frozen) + head") for lev in ("fine", "coarse") for unit in UNITS]
        for s in SPL: rows += [row_of(D, [f"B7_dino_s{s}"], lev, unit, block="B7", model="DINOv2 (frozen) + head", split=s) for lev in ("fine", "coarse") for unit in UNITS]
        pd.DataFrame(rows).round(7).to_csv(OUT / "v9_B7_DINOv2.csv", index=False); comps += compare(D, "F DINOv2 (B7)", "DINOv2 - Swin (seed 42), mean of 3 splits", list(dino), [f"B1_swin_s{s}_seed42" for s in SPL])
        ch = {s: json.loads((R / f"B7_dino_s{s}" / "choice.json").read_text())["chosen"] for s in SPL if (R / f"B7_dino_s{s}" / "choice.json").exists()}; notes.append(f"B7 heads chosen on validation: {ch}")
    else:
        notes.append("B7 incomplete")
    # ---------------------------------------------------------------- B8
    tj = R / "B8_timing" / "timing.json"
    if tj.exists():
        t = json.loads(tj.read_text()); rows = []
        for k in ("swin", "vlm_features_only", "vlm_features_plus_swin"):
            if k in t: rows.append({"model": k, "gpu": t["gpu"], **{x: v for x, v in t[k].items() if not isinstance(v, dict)}})
        pd.DataFrame(rows).to_csv(OUT / "v9_B8_Timing.csv", index=False)
    else:
        notes.append("B8 missing")
    # ---------------------------------------------------------------- B9 (descriptive only)
    nr = pd.read_csv(IE / "New_Records_Candidates.csv"); rows = []
    fall_of = {m: ("DOM19208+DOM23159" if m in ("DOM19208", "DOM23159") else m) for m in nr.meteorite_id.unique()}
    for s in SPL:
        for cfg in ("swin", "bal"):
            f = R / f"B9_{cfg}_s{s}" / "scores.npz"
            if not f.exists(): notes.append(f"B9 missing {f.parent.name}"); continue
            z = np.load(f, allow_pickle=True); pf, pc = ev.softmax(z["fine_logit"]), ev.softmax(z["coarse_logit"]); fl, cl = list(z["fine_labels"]), list(z["coarse_labels"])
            stem = {Path(i).stem: k for k, i in enumerate(z["image_id"])}; nr["k"] = nr.file.map(lambda x: stem.get(Path(x).stem))
            for m, g in nr.dropna(subset=["k"]).groupby("meteorite_id"):
                ix = g.k.astype(int).values; ty = fl[pf[ix].mean(0).argmax()]; gr = cl[pc[ix].mean(0).argmax()]; tc = g.classification.iloc[0].strip(); gc = g.broad_group.iloc[0]
                rows.append({"model": cfg, "split_model": s, "meteorite_id": m, "recorded_fall": fall_of[m], "images": len(g), "classification": tc, "broad_group": gc, "pred_group": gr, "group_correct": gr == gc,
                             "in_32_types": bool(g.in_32_types.iloc[0]), "pred_type": ty, "type_correct": (ty == tc) if bool(g.in_32_types.iloc[0]) else np.nan,
                             "group_confidence": float(pc[ix].mean(0).max()), "type_confidence": float(pf[ix].mean(0).max())})
    if rows:
        F9 = pd.DataFrame(rows); F9.round(5).to_csv(IE / "Final_Holdout_Results.csv", index=False)
        print(F9.groupby(["model", "split_model"]).agg(group_correct=("group_correct", "sum"), meteorites=("meteorite_id", "size"), type_correct=("type_correct", "sum")).to_string())
    # ---------------------------------------------------------------- comparisons
    if comps:
        X = pd.DataFrame(comps); X["p_holm"] = np.nan; X["comparisons_in_holm_group"] = 0
        for _, ix in X.groupby(["family", "unit", "metric"]).groups.items():
            X.loc[ix, "p_holm"] = ev.holm(X.loc[ix, "p_unadjusted"]); X.loc[ix, "comparisons_in_holm_group"] = len(ix)
        X.round(7).to_csv(OUT / "v9_Statistical_Comparisons.csv", index=False)
        print(X[(X.level == "type") & (X.metric == "accuracy")][["family", "comparison", "unit", "difference", "low_unadjusted", "high_unadjusted", "p_unadjusted", "p_holm"]].round(3).to_string(index=False))
    (OUT / "v9_analysis_notes.txt").write_text("\n".join(notes) + "\n"); print("notes:", notes)


if __name__ == "__main__":
    main()
