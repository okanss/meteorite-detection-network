#!/usr/bin/env python3
"""v9 brief, item 8: selective classification and calibration with fall-clustered uncertainty, fall-balanced versions and
group-specific rejection. Saved predictions only.

Rules as in v7 (14_reliability.py): probabilities divided by a temperature fitted on the validation images of the same model and split;
one confidence per meteorite = highest mean calibrated probability over its images; the operating point is the lowest confidence at which
the validation meteorites with at least that confidence reach the target accuracy (95% broad groups, 80% types; at least 20 meteorites).
New in v9:
  - accuracy-coverage and risk-coverage curves on a coverage grid, AURC, with 95% intervals from 10,000 bootstrap resamples of falls;
  - at the validation-selected operating point: test coverage and accuracy with intervals, meteorite-weighted and fall-balanced
    (each meteorite weighted 1/n_f, n_f = test meteorites of its fall);
  - accuracy at a fixed coverage of 80% (the most confident 80% of test meteorites; uses the test ranking only, not its labels);
  - rejection rate and accuracy before/after rejection per true broad group, per type and per bin of training falls of the type;
  - calibration per image and per meteorite (ECE, Brier, NLL, before and after temperature scaling) and reliability-diagram bins.
Models: Swin patches, Swin whole image, balanced Swin (three splits); the v8 combination (VLM features + Swin, fine-tuned), whose
fused probabilities are used as they are (no further temperature; its group is the group of its type answer, with the summed probability
of that group as confidence). Three-split values are means of the three splits with one fall resample for all splits.
Outputs: v9/Statistical_Analysis/Selective_Classification_Results.csv, Selective_Curves.csv, Selective_By_Group.csv,
Calibration_Results.csv, Calibration_Reliability_Bins.csv."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("fb", HERE / "Fall_Balanced_Evaluation.py"); fb = importlib.util.module_from_spec(_s); _s.loader.exec_module(fb)
ev, st, B = fb.ev, fb.st, fb.B; OUT = fb.V9 / "Statistical_Analysis"
M = pd.read_csv(fb.V7 / "Split_Manifest.csv", dtype=str, keep_default_na=False).set_index("image_id"); G = dict(zip(M.fine_label, M.coarse_label))
TARGET = {"fine": .80, "coarse": .95}; GRID = np.round(np.arange(.05, 1.0001, .05), 2)
SWIN = {"Swin, patches": st.PATCH, "Swin, whole image": st.WHOLE, "Swin, balanced": st.FINAL}
HYB = {"VLM features + Swin (v8)": [("T2_probe_v7tuned", 0), ("T2_probe_v7tuned_seed1", 1), ("T2_probe_v7tuned_seed2", 2)]}
TF = pd.read_csv(fb.V7 / "Experiments/analysis/reliability/accuracy_by_training_falls.csv")


def train_falls_bin(split):
    tr = M[(M[f"fall_disjoint_seed{split}"] == "train") & (M.subset == "min50")]; n = tr.groupby("fine_label").fall_group_id.nunique()
    return {k: ("<10 falls" if v < 10 else ("10-29 falls" if v < 30 else ">=30 falls")) for k, v in n.items()}


def meteorite_table(image_ids, P, labels, y_idx):
    m = pd.Series([M.meteorite_id[i] for i in image_ids]); Q = pd.DataFrame(P).groupby(m.values).mean(); yy = pd.Series(y_idx).groupby(m.values).first().reindex(Q.index)
    t = pd.DataFrame({"meteorite": Q.index, "conf": Q.values.max(1), "pred": np.array(labels)[Q.values.argmax(1)], "true": np.array(labels)[yy.values]})
    t["fall"] = t.meteorite.map(M.reset_index().drop_duplicates("meteorite_id").set_index("meteorite_id").fall_group_id); return t


def load(name, s, lev):
    """per split: (val table, test table, per-image test probabilities before/after temperature, labels, temperature)"""
    if name in SWIN:
        r = SWIN[name][s]; zt, zv = (np.load(fb.RUNS7 / r / f"{p}_logits.npz", allow_pickle=True) for p in ("test", "val")); lab = list(zt[f"{lev}_labels"])
        T = ev.fit_temperature(zv[f"{lev}_logit_mean"], zv[f"true_{lev}"]); Pv, Pt = (ev.softmax(z[f"{lev}_logit_mean"] / T) for z in (zv, zt))
        return meteorite_table(zv["image_id"], Pv, lab, zv[f"true_{lev}"]), meteorite_table(zt["image_id"], Pt, lab, zt[f"true_{lev}"]), (ev.softmax(zt[f"{lev}_logit_mean"]), Pt, zt[f"true_{lev}"]), T
    run, k = HYB[name][s]; z = {p: np.load(fb.RUNS8 / run / f"{p}_probs_fused_split{k}.npz", allow_pickle=True) for p in ("val", "test")}; lab = list(z["test"]["labels"]); out = []
    for p in ("val", "test"):
        P, y = z[p]["prob"], z[p]["true"]
        if lev == "coarse":
            groups = sorted(set(G[l] for l in lab)); Gm = np.array([[G[l] == g for g in groups] for l in lab], float); PG = P @ Gm
            t = meteorite_table(z[p]["image_id"], P, lab, y); mg = pd.Series([M.meteorite_id[i] for i in z[p]["image_id"]]); PGm = pd.DataFrame(PG).groupby(mg.values).mean().reindex(t.meteorite)
            t["pred"] = t.pred.map(G); t["true"] = t.true.map(G); t["conf"] = [PGm.loc[mm].values[groups.index(g)] for mm, g in zip(t.meteorite, t.pred)]
        else:
            t = meteorite_table(z[p]["image_id"], P, lab, y)
        out.append(t)
    return out[0], out[1], None, 1.0


def threshold(v, target):
    o = np.argsort(-v.conf.values); k = (v.pred.values == v.true.values)[o]; run = np.cumsum(k) / np.arange(1, len(o) + 1); ok = np.where((run >= target) & (np.arange(len(o)) >= 19))[0]
    return v.conf.values[o][ok[-1]] if len(ok) else np.inf


def boot_stats(parts, fall_balanced=False):
    """parts: list of (test table, threshold). Returns point estimates and B-replicate arrays (mean over parts) of coverage/accuracy at the
    operating point, accuracy at 80% coverage, accuracy on the coverage grid and AURC."""
    falls = sorted(set().union(*[set(t.fall) for t, _ in parts])); ix = {f: i for i, f in enumerate(falls)}; n = len(falls)
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B).astype(float); W = np.vstack([np.ones(n), W])     # row 0 = point estimate
    acc_op, cov_op, acc80, aurc, grid = [], [], [], [], []
    for t, th in parts:
        o = np.argsort(-t.conf.values, kind="stable"); t = t.iloc[o]; c = (t.pred.values == t.true.values).astype(float); f = np.array([ix[x] for x in t.fall])
        base = 1.0 / t.groupby("fall").fall.transform("size").values if fall_balanced else np.ones(len(t)); w = W[:, f] * base          # (B+1) x n
        cw, cc = np.cumsum(w, 1), np.cumsum(w * c, 1); tot = cw[:, -1:]; cov = cw / tot; acc = cc / np.maximum(cw, 1e-12)
        keep = (t.conf.values >= th).astype(float); cov_op.append((w * keep).sum(1) / tot[:, 0]); acc_op.append((w * keep * c).sum(1) / np.maximum((w * keep).sum(1), 1e-12))
        idx80 = np.argmax(cov >= .8 - 1e-12, axis=1); acc80.append(acc[np.arange(len(acc)), idx80])
        risk = 1 - acc; aurc.append(np.sum((risk[:, 1:] + risk[:, :-1]) / 2 * np.diff(cov, axis=1), 1) + risk[:, 0] * cov[:, 0])
        grid.append(np.stack([acc[np.arange(len(acc)), np.argmax(cov >= g - 1e-12, axis=1)] for g in GRID], 1))
    m = lambda L: np.mean(L, axis=0)
    return {"coverage_at_operating_point": m(cov_op), "accuracy_at_operating_point": m(acc_op), "accuracy_at_80pct_coverage": m(acc80), "aurc": m(aurc)}, m(grid)


def main():
    res, curves, bygrp, cal, bins = [], [], [], [], []
    for name in [*SWIN, *HYB]:
        for lev in ("coarse", "fine"):
            parts = []
            for s in range(3):
                v, t, img, T = load(name, s, lev); th = threshold(v, TARGET[lev]); parts.append((t, th))
                for fbal in (False, True):
                    sc, gr = boot_stats([(t, th)], fbal)
                    for k, a in sc.items(): res.append({"model": name, "level": fb.LEV[lev], "split": f"split {s+1}", "weighting": "fall-balanced" if fbal else "meteorite", "metric": k, "value": a[0], "low": ev.ci(a[1:])[0], "high": ev.ci(a[1:])[1], "threshold": th, "target_on_validation": TARGET[lev], "meteorites": len(t)})
                # group- and type-specific rejection at the operating point
                tb = train_falls_bin(s); t2 = t.assign(kept=t.conf >= th, ok=t.pred == t.true)
                for col, keyf in (("true_broad_group", lambda d: d.true.map(G) if lev == "fine" else d.true), ("true_type", lambda d: d.true if lev == "fine" else None), ("training_falls_of_type", lambda d: d.true.map(tb) if lev == "fine" else None)):
                    key = keyf(t2)
                    if key is None: continue
                    for k, g in t2.groupby(key):
                        bygrp.append({"model": name, "level": fb.LEV[lev], "split": f"split {s+1}", "by": col, "class": k, "meteorites": len(g), "rejected_share": 1 - g.kept.mean(),
                                      "accuracy_before": g.ok.mean(), "accuracy_after": g[g.kept].ok.mean() if g.kept.any() else np.nan, "kept": int(g.kept.sum())})
                if img is not None:
                    P0, P1, y = img; Pm = None
                    for lab_, P in (("before", P0), ("after", P1)):
                        c = ev.calibration(P, y); cal.append({"model": name, "level": fb.LEV[lev], "split": f"split {s+1}", "unit": "image", "temperature": lab_, "T": 1.0 if lab_ == "before" else T, **c})
                        conf = P.max(1); corr = P.argmax(1) == y; e = np.linspace(0, 1, 11)
                        for lo, hi in zip(e[:-1], e[1:]):
                            mm = (conf > lo) & (conf <= hi)
                            if mm.sum(): bins.append({"model": name, "level": fb.LEV[lev], "split": f"split {s+1}", "temperature": lab_, "bin": f"{lo:.1f}-{hi:.1f}", "images": int(mm.sum()), "mean_confidence": conf[mm].mean(), "accuracy": corr[mm].mean()})
                    tm = t.assign(ok=(t.pred == t.true).astype(float)); cal.append({"model": name, "level": fb.LEV[lev], "split": f"split {s+1}", "unit": "meteorite (after)", "temperature": "after", "T": T,
                                                                                    "ece": float(np.sum([abs(g.ok.mean() - g.conf.mean()) * len(g) for _, g in tm.groupby(pd.cut(tm.conf, np.linspace(0, 1, 16)), observed=True)]) / len(tm)), "brier": np.nan, "nll": np.nan, "mean_confidence": tm.conf.mean()})
            for fbal in (False, True):
                sc, gr = boot_stats(parts, fbal)
                for k, a in sc.items(): res.append({"model": name, "level": fb.LEV[lev], "split": "mean of three splits", "weighting": "fall-balanced" if fbal else "meteorite", "metric": k, "value": a[0], "low": ev.ci(a[1:])[0], "high": ev.ci(a[1:])[1], "target_on_validation": TARGET[lev], "meteorites": sum(len(t) for t, _ in parts)})
                for j, g in enumerate(GRID): curves.append({"model": name, "level": fb.LEV[lev], "weighting": "fall-balanced" if fbal else "meteorite", "coverage": g, "accuracy": gr[0, j], "low": ev.ci(gr[1:, j])[0], "high": ev.ci(gr[1:, j])[1]})
    R = pd.DataFrame(res); R.round(7).to_csv(OUT / "Selective_Classification_Results.csv", index=False); pd.DataFrame(curves).round(7).to_csv(OUT / "Selective_Curves.csv", index=False)
    Gp = pd.DataFrame(bygrp); Gp.round(7).to_csv(OUT / "Selective_By_Group.csv", index=False); pd.DataFrame(cal).round(7).to_csv(OUT / "Calibration_Results.csv", index=False); pd.DataFrame(bins).round(7).to_csv(OUT / "Calibration_Reliability_Bins.csv", index=False)
    show = R[R.split == "mean of three splits"].pivot_table(index=["model", "level", "weighting"], columns="metric", values="value", sort=False).round(3); print(show.to_string())
    g = Gp[(Gp.by == "true_broad_group") & (Gp.level == "group")].groupby(["model", "class"])[["meteorites", "rejected_share", "accuracy_before", "accuracy_after"]].agg({"meteorites": "sum", "rejected_share": "mean", "accuracy_before": "mean", "accuracy_after": "mean"}).round(3)
    print(g.loc[["Swin, whole image", "Swin, balanced"]].to_string())


if __name__ == "__main__":
    main()
