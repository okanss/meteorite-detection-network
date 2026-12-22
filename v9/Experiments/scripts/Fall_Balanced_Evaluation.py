#!/usr/bin/env python3
"""v9 brief, item 3: image-level, meteorite-level and fall-balanced meteorite-level evaluation of the saved test predictions.

No model is retrained. The predictions are those of v7 (`v7/Experiments/results_20261218/runs`) and v8
(`v8/Experiments/results_20261220_0531/runs`), read with the v7/v8 loaders (`13_statistics.Data`, `v8_03_statistics.Data8`),
so the per-image answers and the per-meteorite answers (mean image probability; generative VLM: majority answer) are exactly those of v7/v8.

Three units of evaluation (each per split; three-split models also as the mean of the three splits):
  image                     every test image has weight 1
  meteorite                 every test meteorite has weight 1 (one answer per meteorite)
  fall-balanced meteorite   every test meteorite has weight 1 / n_f, where n_f is the number of test meteorites of its recorded fall
                            (pairing group) in that split, so every held-out fall contributes a total weight of 1:
                            A_FB = (1/F) sum_f (1/n_f) sum_i 1(yhat_fi = y_fi).
                            Labels are taken per meteorite; meteorites of one fall are not forced to share a label.
Fall balancing (weights over falls) is different from class balancing (macro averages over classes): both are reported.

Metrics from weighted confusion counts, averaged over the classes present in the test set (as in v7):
  accuracy, macro-F1 (2 C_kk / (row_k + col_k)), macro-precision (C_kk / col_k, 0 if never predicted), macro-recall = balanced accuracy,
  and per-class recall, precision and F1.
Intervals: 95 %, 10,000 bootstrap resamples of whole falls (numpy default_rng(0), as v7); a three-split mean applies one resample of
falls to all three test sets at once. With all weights 1, the code reproduces v7's Experiment_Results.csv and Three_Split_Averages.csv
(checked below by assertion).

Comparisons: the families of v7 (A, B, I) and v8 (K summary, exploratory) are kept, each comparison is recomputed at the three
units, paired bootstrap of falls, Holm within family x unit x metric; unadjusted P and intervals are reported beside Holm P.

    python3 Fall_Balanced_Evaluation.py --out ../../Statistical_Analysis
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; V9 = HERE.parents[1]; PROJ = V9.parent
V7, V8 = PROJ / "v7", PROJ / "v8"
_s = importlib.util.spec_from_file_location("v803", V8 / "Experiments/scripts/v8_03_statistics.py"); v803 = importlib.util.module_from_spec(_s); _s.loader.exec_module(v803)
st, ev, B = v803.st, v803.ev, v803.B
RUNS7 = V7 / "Experiments/results_20261218/runs"; RUNS8 = V8 / "Experiments/results_20261220_0531/runs"
LEV = {"fine": "type", "coarse": "group"}
UNITS = ("image", "meteorite", "fall-balanced meteorite")

# model: (label, runs per split (None = not run on that split), group from type answer?)
MODELS = {
    "densenet": ("DenseNet121", st.DENSE),
    "swin_patch": ("Swin, patches", st.PATCH),
    "swin_whole": ("Swin, whole image", st.WHOLE),
    "swin_balanced": ("Swin, whole image, balanced by type and fall (training)", st.FINAL),
    "vlm_generative": ("VLM, free answer (generative)", ["V_masked_B0_test", None, None]),
    "vlm_32types": ("VLM, answers limited to the 32 types", [st.ONLY32, None, None]),
    "vlm_feat_orig": ("VLM features, original model", st.FEATB),
    "vlm_feat_tuned": ("VLM features, fine-tuned model (v7)", [st.FEATT[0], None, None]),
    "vlm_feat_orig_swin": ("VLM features + Swin, original model (v8)", [f"v8base_s{s}" for s in range(3)]),
    "vlm_feat_tuned_swin": ("VLM features + Swin, fine-tuned model (v8, selected)", [f"v8tuned_s{s}" for s in range(3)]),
}
V8FILES = {**{f"v8base_s{s}": RUNS8 / f"T2_probe_base/test_probs_fused_split{s}.npz" for s in range(3)},
           "v8tuned_s0": RUNS8 / "T2_probe_v7tuned/test_probs_fused_split0.npz", "v8tuned_s1": RUNS8 / "T2_probe_v7tuned_seed1/test_probs_fused_split1.npz",
           "v8tuned_s2": RUNS8 / "T2_probe_v7tuned_seed2/test_probs_fused_split2.npz"}
# comparisons: (family, text, first model, second model, levels, splits used: "all" = three-split mean, "s1"/"s2"/"s3" = one split)
COMPARISONS = [
    ("A main models (three splits)", "Swin patches - DenseNet121", "swin_patch", "densenet", ("fine",), "all"),
    ("A main models (three splits)", "Swin whole image - Swin patches", "swin_whole", "swin_patch", ("fine", "coarse"), "all"),
    ("A main models (three splits)", "Swin balanced - Swin whole image", "swin_balanced", "swin_whole", ("fine", "coarse"), "all"),
    ("B VLM (split 1)", "VLM - Swin patches", "vlm_generative", "swin_patch", ("fine", "coarse"), "s1"),
    ("B VLM (split 1)", "VLM - Swin whole image", "vlm_generative", "swin_whole", ("fine", "coarse"), "s1"),
    ("I VLM without further training", "VLM limited to 32 types - VLM free answer", "vlm_32types", "vlm_generative", ("fine", "coarse"), "s1"),
    ("I VLM without further training", "VLM limited to 32 types - Swin whole image", "vlm_32types", "swin_whole", ("fine", "coarse"), "s1"),
    ("I VLM without further training", "VLM features, original model - Swin whole image", "vlm_feat_orig", "swin_whole", ("fine", "coarse"), "all"),
    ("I VLM without further training", "VLM features, fine-tuned model - VLM free answer", "vlm_feat_tuned", "vlm_generative", ("fine", "coarse"), "s1"),
    # family K as in v8 (Holm over split 2, split 3 and the three-split mean, type and group: 6 per unit and metric)
    ("K v8 selected adaptation, with the mean (as v8)", "VLM features + Swin, fine-tuned - Swin whole image", "vlm_feat_tuned_swin", "swin_whole", ("fine", "coarse"), "s2"),
    ("K v8 selected adaptation, with the mean (as v8)", "VLM features + Swin, fine-tuned - Swin whole image", "vlm_feat_tuned_swin", "swin_whole", ("fine", "coarse"), "s3"),
    ("K v8 selected adaptation, with the mean (as v8)", "VLM features + Swin, fine-tuned - Swin whole image", "vlm_feat_tuned_swin", "swin_whole", ("fine", "coarse"), "all"),
    ("X exploratory (v8)", "VLM features + Swin, original - Swin whole image", "vlm_feat_orig_swin", "swin_whole", ("fine", "coarse"), "all"),
]


def table(D, run, lev, unit):
    """one row per evaluated unit: true, pred, fall, weight"""
    if unit == "image":
        p, _ = D.pred(run); t = pd.DataFrame({"true": p[f"true_{lev}"].values, "pred": p[f"pred_{lev}"].values, "fall": p.cluster.values}); t["w"] = 1.0
    else:
        m = D.meteorite(run, lev); t = pd.DataFrame({"meteorite": m.index.values, "true": m[f"true_{lev}"].values, "pred": m.pred.values, "fall": m.cluster.values})
        t["w"] = 1.0 / t.groupby("fall").fall.transform("size") if unit.startswith("fall") else 1.0
    return t


def wcounts(t, ix, labels):
    """per-fall weighted counts: correct, true and predicted weight per class (classes = labels; other predictions count as wrong)"""
    n = len(ix); li = {l: i for i, l in enumerate(labels)}; K = len(labels); c = np.array([ix[f] for f in t.fall]); ti = np.array([li[x] for x in t.true]); pi = np.array([li.get(x, K) for x in t.pred]); w = t.w.values
    A, T, Q = np.zeros((n, K)), np.zeros((n, K)), np.zeros((n, K + 1))
    np.add.at(A, (c, ti), w * (ti == pi)); np.add.at(T, (c, ti), w); np.add.at(Q, (c, pi), w)
    return A, T, Q[:, :K]


def scores(A, T, Q):
    present = T > 0
    f1 = np.where(present, 2 * A / np.maximum(T + Q, 1e-12), np.nan); rec = np.where(present, A / np.maximum(T, 1e-12), np.nan); pre = np.where(present, np.where(Q > 0, A / np.maximum(Q, 1e-12), 0.0), np.nan)
    return {"accuracy": A.sum(-1) / np.maximum(T.sum(-1), 1e-12), "macro_f1": np.nanmean(f1, axis=-1), "macro_precision": np.nanmean(pre, axis=-1), "macro_recall": np.nanmean(rec, axis=-1)}


METRICS = ("accuracy", "macro_f1", "macro_precision", "macro_recall")


def dist(D, runs, lev, unit):
    """point estimate, bootstrap distribution and per-split values, averaged over the given runs; one fall resample for all runs (as st.dist)"""
    parts = [table(D, r, lev, unit) for r in runs]; falls = sorted(set().union(*[set(x.fall) for x in parts])); ix = {f: i for i, f in enumerate(falls)}; n = len(falls)
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B).astype(float); pt, ds = [], []
    for t in parts:
        labels = sorted(set(t.true)); A, T, Q = wcounts(t, ix, labels); pt.append(scores(A.sum(0), T.sum(0), Q.sum(0))); ds.append(scores(W @ A, W @ T, W @ Q))
    return {k: (float(np.mean([x[k] for x in pt])), np.mean([x[k] for x in ds], axis=0), [float(x[k]) for x in pt]) for k in METRICS}, parts


def per_class(t, labels):
    rows = []
    for k in labels:
        tp = t.w[(t.true == k) & (t.pred == k)].sum(); tr = t.w[t.true == k].sum(); pr = t.w[t.pred == k].sum()
        rows.append({"class": k, "true_weight": tr, "predicted_weight": pr, "recall": tp / tr if tr else np.nan, "precision": tp / pr if pr else (0.0 if tr else np.nan), "f1": 2 * tp / (tr + pr) if tr + pr else np.nan})
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(V9 / "Statistical_Analysis")); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    D = v803.Data8(RUNS7, V7, V8FILES); D.v2 = PROJ / "runpod_results/E1_vlm_fine/answers_scored.csv"
    v7r = pd.read_csv(V7 / "Experiment_Results.csv"); v7a = pd.read_csv(V7 / "Experiments/analysis/stats/Three_Split_Averages.csv")
    res, pcl, cm = [], [], []
    for key, (label, runs) in MODELS.items():
        avail = [(s, r) for s, r in enumerate(runs) if r]; scope = "three splits" if len(avail) == 3 else "split 1 only"
        for lev in ("fine", "coarse"):
            for unit in UNITS:
                for which, rr in [*[(f"split {s+1}", [r]) for s, r in avail], *([("mean of three splits", [r for _, r in avail])] if len(avail) == 3 else [])]:
                    d, parts = dist(D, rr, lev, unit); row = {"model": key, "label": label, "scope": scope, "split": which, "level": LEV[lev], "unit": unit,
                                                            "n": int(sum(len(x) for x in parts)) if len(rr) == 1 else "", "falls": int(parts[0].fall.nunique()) if len(rr) == 1 else ""}
                    for k in METRICS:
                        lo, hi = ev.ci(d[k][1]); row.update({k: d[k][0], f"{k}_low": lo, f"{k}_high": hi})
                    if len(rr) == 3: row["per_split_accuracy"] = " / ".join(f"{x:.4f}" for x in d["accuracy"][2]); row["per_split_macro_f1"] = " / ".join(f"{x:.4f}" for x in d["macro_f1"][2])
                    res.append(row)
                    # reproduction checks against v7 (weights 1): image and meteorite units, accuracy and macro-F1 with intervals
                    if unit in ("image", "meteorite") and not key.startswith("vlm_feat_") or (key in ("vlm_feat_orig", "vlm_feat_tuned") and unit in ("image", "meteorite")):
                        q = v7r[(v7r.run == rr[0]) & (v7r.level == LEV[lev]) & (v7r.unit == unit)] if len(rr) == 1 else v7a[(v7a.model == {"densenet": "DenseNet121, fine", "swin_patch": "Swin, patches", "swin_whole": "Swin, whole image", "swin_balanced": "Swin, whole image, balanced", "vlm_feat_orig": "VLM features, original model"}.get(key, "?")) & (v7a.level == LEV[lev]) & (v7a.unit == unit)]
                        if len(q) == 1 and not (unit == "meteorite" and lev == "coarse" and key.startswith("densenet")):
                            for k in ("accuracy", "accuracy_low", "accuracy_high", "macro_f1", "macro_f1_low", "macro_f1_high"):
                                assert abs(row[k] - q.iloc[0][k]) < 2e-6, (key, which, lev, unit, k, row[k], q.iloc[0][k])
                            row["reproduces_v7"] = True
                    if len(rr) == 1:
                        t = parts[0]; labels = sorted(set(t.true))
                        for r in per_class(t, labels): pcl.append({"model": key, "split": which, "level": LEV[lev], "unit": unit, **r})
                        if unit != "image":
                            g = t.groupby(["true", "pred"]).w.sum().reset_index()
                            for r in g.itertuples(): cm.append({"model": key, "split": which, "level": LEV[lev], "unit": unit, "true": r.true, "pred": r.pred, "weight": r.w})
    R = pd.DataFrame(res); R.round(7).to_csv(out / "Fall_Balanced_Results.csv", index=False); pd.DataFrame(pcl).round(7).to_csv(out / "Fall_Balanced_Per_Class.csv", index=False); pd.DataFrame(cm).round(7).to_csv(out / "Fall_Balanced_Confusion_Matrices.csv", index=False)
    print("reproduction of v7 at image and meteorite level:", int(R.get("reproduces_v7", pd.Series(dtype=bool)).fillna(False).sum()), "rows checked")

    rows = []
    for fam, text, x, y, levs, sp in COMPARISONS:
        k_ = None if sp == "all" else int(sp[1]) - 1; xr = [r for r in MODELS[x][1] if r] if sp == "all" else [MODELS[x][1][k_]]; yr = MODELS[y][1] if sp == "all" else [MODELS[y][1][k_]]
        for lev in levs:
            for unit in UNITS:
                for i, j in zip(xr, yr): assert set(D.pred(i)[0].image_id) == set(D.pred(j)[0].image_id), (i, j)
                (dx, _), (dy, _) = dist(D, xr, lev, unit), dist(D, yr, lev, unit)
                mc = []
                if unit == "meteorite":
                    for i, j in zip(xr, yr):
                        p, q = D.meteorite(i, lev), D.meteorite(j, lev); mc.append(ev.mcnemar_exact((p.pred == p[f"true_{lev}"]).values, (q.pred == q[f"true_{lev}"]).reindex(p.index).values))
                for k in ("accuracy", "macro_f1"):
                    d = dx[k][1] - dy[k][1]; lo, hi = ev.ci(d)
                    rows.append({"family": fam, "comparison": text, "splits": "three-split mean" if sp == "all" else f"split {sp[1]}", "level": LEV[lev], "unit": unit, "metric": k,
                                 "first": dx[k][0], "second": dy[k][0], "difference": dx[k][0] - dy[k][0], "low_unadjusted": lo, "high_unadjusted": hi,
                                 "p_unadjusted": float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 2 / B)),
                                 "mcnemar_first_only / second_only / p (secondary; meteorites assumed independent)": "; ".join(f"{m['a_only_correct']}/{m['b_only_correct']}/{m['p_mcnemar_exact']:.3g}" for m in mc) if (mc and k == "accuracy") else ""})
    C = pd.DataFrame(rows); C["p_holm"] = np.nan; C["comparisons_in_holm_group"] = 0
    for _, ix in C.groupby(["family", "unit", "metric"]).groups.items():
        C.loc[ix, "p_holm"] = ev.holm(C.loc[ix, "p_unadjusted"]); C.loc[ix, "comparisons_in_holm_group"] = len(ix)
    C["correction"] = "Holm within family x unit x metric"; C.round(7).to_csv(out / "Fall_Balanced_Statistical_Comparisons.csv", index=False)
    show = R[(R.level == "type") & R.split.isin(["mean of three splits", "split 1"]) & ((R.scope == "three splits") == (R.split == "mean of three splits"))]
    print(show.pivot_table(index="model", columns="unit", values="accuracy", sort=False).round(3).to_string())
    print(C[C.level == "type"][["comparison", "unit", "metric", "difference", "low_unadjusted", "high_unadjusted", "p_unadjusted", "p_holm"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
