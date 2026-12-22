#!/usr/bin/env python3
"""Follow-up to v9_10_analysis.py (22 Dec 2026, after the v9 GPU results were seen). Two kinds of output, kept apart:

A. Required by V9_Protocol.md but missing from v9_10_analysis.py; adds columns to Statistical_Analysis/v9_Statistical_Comparisons.csv
   (no existing column is changed):
     p_permutation_falls                 paired comparisons: whole falls swapped between the two models (perm_p of v9_04_statistics.py)
     low/high_bonferroni                 simultaneous interval, level 1 - 0.05/m, m = comparisons in the Holm group (as in Phase 1)
     low/high/p_joint_resample           comparisons of different test sets only: one resample of the union of falls for both sides
                                         (v9_10 resampled each side's falls separately although the test sets share falls)
B. POST HOC, not in the protocol, descriptive; files named v9_posthoc_*:
     v9_posthoc_Split_Gap.csv            type accuracy per image by split type and size of the recorded fall, with and without MIL03377
     v9_posthoc_Exposure_Coverage.csv    how many test falls have the intended exposure in C1/C2, and the comparison on those falls only
     v9_posthoc_CV_MIL03377.csv          5-fold cross-validation with and without the fall MIL03377
     ../Learning_Curves/v9_posthoc_Subset_Composition.csv   falls and images of rare/common types and of MIL03377 in every training subset,
                                         share of test images answered CO3.05, recall of rare types with intervals (image and fall-balanced)
C. Brief item 8 for the principal v9 models (B1; rules of v9_05_selective.py, chosen on validation only): v9_Selective_Results.csv,
   v9_Selective_Curves.csv, v9_Selective_By_Group.csv. Mean over 3 splits x 3 seeds, one resample of falls for all nine runs.

   A run whose validation meteorites never reach the target has no operating point: it is left out of the two operating-point
   metrics (runs_with_operating_point says how many remain) but stays in the curves, AURC and accuracy at 80% coverage.

    python3 -I v9_11_followup.py --runs <results>/runs [--parts A B C]     (the parts are independent and can run at the same time)
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def mod(name, f):
    s = importlib.util.spec_from_file_location(name, HERE / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


s4 = mod("s4", "v9_04_statistics.py"); s5 = mod("s5", "v9_05_selective.py"); fb = s4.fb
ev, B, LEV, UNITS = fb.ev, fb.B, fb.LEV, fb.UNITS; V9 = fb.V9; OUT = V9 / "Statistical_Analysis"; LC = V9 / "Learning_Curves"; SP9 = V9 / "Experiments/splits_v9"
SPL, SEEDS = (1, 2, 3), (42, 43, 44); MIL = "MIL03377"
rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
boot_p = lambda d: float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 2 / B))
SW, BA = ([f"B1_{c}_s{s}_seed{x}" for s in SPL for x in SEEDS] for c in ("swin", "bal")); S42 = [f"B1_swin_s{s}_seed42" for s in SPL]


def runs_of(text):
    """the two run lists of a comparison, exactly as in v9_10_analysis.py"""
    V = {"image-level": {v: [f"B2_imagelevel_{v}"] for v in ("orig444", "mask444")}, "meteorite-disjoint": {v: [f"B2_metdisj_s{s}_{v}" for s in SPL] for v in ("orig444", "mask444")},
         "fall-disjoint": {"orig444": [f"B2_falldisj_s{s}_orig444" for s in SPL], "mask444": S42}}
    C = {c: [f"B3_C{c}_seed{x}" for x in SEEDS] for c in (1, 2, 3)}
    if text.startswith("balanced Swin"): return BA, SW
    if text.endswith("labels covered - labels visible"): k = text.split(":")[0]; return V[k]["mask444"], V[k]["orig444"]
    if "(different test sets)" in text: v, r = text.replace(" (different test sets)", "").split(": "); x, y = r.split(" - "); return V[x][v], V[y][v]
    if text.startswith("C1 same"): return C[1], C[3]
    if text.startswith("C2 same"): return C[2], C[3]
    if text == "C1 - C2": return C[1], C[2]
    if text.startswith("B more falls"): return tuple([f"B6_div_{a}_d{d}" for d in range(3)] for a in ("B_more_falls", "A_fewer_falls"))
    if text.startswith("DINOv2"): return [f"B7_dino_s{s}" for s in SPL], S42
    raise KeyError(text)


def joint(D, xr, yr, lev, unit):
    """difference of two means over runs with one resample of the union of all falls"""
    P = [[fb.table(D, r, lev, unit) for r in rr] for rr in (xr, yr)]; falls = sorted(set().union(*[set(t.fall) for q in P for t in q])); ix = {f: i for i, f in enumerate(falls)}; n = len(falls)
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B).astype(float); m = []
    for q in P:
        d = []
        for t in q: A, T, Q = fb.wcounts(t, ix, sorted(set(t.true))); d.append(fb.scores(W @ A, W @ T, W @ Q))
        m.append({k: np.mean([x[k] for x in d], 0) for k in ("accuracy", "macro_f1")})
    return {k: m[0][k] - m[1][k] for k in m[0]}


def ratio_ci(falls, num, den):
    """share num/den with a 95% interval from resampling falls"""
    g = pd.DataFrame({"f": falls, "a": num, "b": den}).groupby("f")[["a", "b"]].sum(); n = len(g)
    if not n: return np.nan, np.nan, np.nan
    if n == 1: return float(g.a.sum() / g.b.sum()), np.nan, np.nan          # one fall: no interval over falls
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B).astype(float); lo, hi = ev.ci((W @ g.a.values) / np.maximum(W @ g.b.values, 1e-12)); return float(g.a.sum() / g.b.sum()), lo, hi


def best(v):
    k = (v.pred.values == v.true.values)[np.argsort(-v.conf.values)]; return float((np.cumsum(k) / np.arange(1, len(k) + 1))[19:].max())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--parts", nargs="+", default=["A", "B", "C"]); a_ = ap.parse_args(); R = Path(a_.runs)
    D = fb.v803.Data8(R, fb.V7, {f"B7_dino_s{s}": R / f"B7_dino_s{s}/test_probs.npz" for s in SPL})
    for part, fn in (("A", part_a), ("B", part_b), ("C", part_c)):
        if part in a_.parts: fn(D, R)


def part_a(D, R):
    X = pd.read_csv(OUT / "v9_Statistical_Comparisons.csv"); inv = {v: k for k, v in LEV.items()}; new = ["p_permutation_falls", "low_bonferroni", "high_bonferroni", "low_joint_resample", "high_joint_resample", "p_joint_resample"]
    X = X.drop(columns=[c for c in new if c in X]).assign(**{c: np.nan for c in new})
    for (text, lev_, unit), g in X.groupby(["comparison", "level", "unit"], sort=False):
        lev = inv[lev_]; xr, yr = runs_of(text); paired = bool(g.paired.iloc[0]); (dx, _), (dy, _) = fb.dist(D, xr, lev, unit), fb.dist(D, yr, lev, unit)
        pp = s4.perm_p(D, xr, yr, lev, unit) if paired else None; jj = None if paired else joint(D, xr, yr, lev, unit)
        for i, r in g.iterrows():
            d = dx[r.metric][1] - dy[r.metric][1]; assert abs(dx[r.metric][0] - dy[r.metric][0] - r.difference) < 1e-6 and abs(boot_p(d) - r.p_unadjusted) < 1e-6, (text, unit, r.metric)   # same comparison as v9_10
            X.loc[i, ["low_bonferroni", "high_bonferroni"]] = ev.ci(jj[r.metric] if jj else d, 1 - .05 / int(r.comparisons_in_holm_group))
            if paired: X.loc[i, "p_permutation_falls"] = pp[r.metric]
            else: X.loc[i, ["low_joint_resample", "high_joint_resample"]] = ev.ci(jj[r.metric]); X.loc[i, "p_joint_resample"] = boot_p(jj[r.metric])
    # Holm on the alternative P values (permutation where paired, joint resample otherwise)
    X["p_holm_alternative"] = np.nan; alt = X.p_permutation_falls.fillna(X.p_joint_resample)
    for _, ix in X.groupby(["family", "unit", "metric"]).groups.items(): X.loc[ix, "p_holm_alternative"] = ev.holm(alt.loc[ix])
    X.round(7).to_csv(OUT / "v9_Statistical_Comparisons.csv", index=False)
    fl = X[(X.p_holm < .05) != (X.p_holm_alternative < .05)]; print("A: rows", len(X), "| Holm conclusions that differ between bootstrap and permutation/joint resample:", len(fl))
    print(fl[["comparison", "level", "unit", "metric", "difference", "p_holm", "p_holm_alternative"]].round(4).to_string(index=False))


def part_b(D, R):
    # ------------------------------------------------------------ B1 split gap
    base = rd(fb.V7 / "Experiments/splits/pairing_min50_seed0.csv").set_index("image_id"); size = base.groupby("group_id").size()
    rr = {"image-level": ["B2_imagelevel_mask444"], "meteorite-disjoint": [f"B2_metdisj_s{s}_mask444" for s in SPL], "fall-disjoint": S42}; rows = []
    for k, L in rr.items():
        p = pd.concat([D.pred(r)[0] for r in L]); n = p.cluster.map(size); ok = (p.pred_fine == p.true_fine).astype(float)
        for name, sel in (("all falls", n > 0), ("without MIL03377", p.cluster != MIL), ("MIL03377 only", p.cluster == MIL), ("falls of 1-9 images", n < 10), ("falls of 10-30 images", (n >= 10) & (n <= 30)), ("falls of 31 or more images, without MIL03377", (n > 30) & (p.cluster != MIL))):
            a, lo, hi = ratio_ci(p.cluster[sel], ok[sel], np.ones(int(sel.sum()))); rows.append({"split_type": k, "test_images_of": name, "splits_pooled": len(L), "images_pooled": int(sel.sum()), "falls": p.cluster[sel].nunique(), "share_of_test_images": sel.mean(), "type_accuracy": a, "low": lo, "high": hi})
    G = pd.DataFrame(rows); G.round(6).to_csv(OUT / "v9_posthoc_Split_Gap.csv", index=False); print("\nB split gap (labels covered)"); print(G.round(3).to_string(index=False))
    # ------------------------------------------------------------ B2 exposure
    E = {c: rd(SP9 / f"exposure_C{c}.csv") for c in (1, 2, 3)}; te = E[1][E[1].split == "test"]; rows = []
    for c, e in E.items():
        tr = e[e.split == "train"]; rows.append({"condition": f"C{c}", "test_images": len(te), "test_meteorites": te.meteorite_id.nunique(), "test_falls": te.group_id.nunique(), "training_images": len(tr), "training_meteorites": tr.meteorite_id.nunique(), "training_falls": tr.group_id.nunique(),
                      "training_images_of_test_meteorites": int(tr.meteorite_id.isin(te.meteorite_id).sum()), "training_images_of_other_meteorites_of_test_falls": int((tr.group_id.isin(te.group_id) & ~tr.meteorite_id.isin(te.meteorite_id)).sum()),
                      "test_meteorites_with_own_images_in_training": len(set(te.meteorite_id) & set(tr.meteorite_id)), "test_falls_with_other_meteorites_in_training": te[te.group_id.isin(tr[~tr.meteorite_id.isin(te.meteorite_id)].group_id)].group_id.nunique()})
    pd.DataFrame(rows).to_csv(OUT / "v9_posthoc_Exposure_Coverage.csv", index=False); print("\nB exposure"); print(pd.DataFrame(rows).T.to_string())
    tr2 = E[2][E[2].split == "train"]; have = set(te.group_id) & set(tr2.group_id); rows = []
    for lab, keep in (("test falls with a sibling meteorite in C2 training", have), ("test falls without a sibling meteorite in C2 training", set(te.group_id) - have)):
        q = {c: pd.concat([D.pred(f"B3_C{c}_seed{x}")[0].assign(seed=x) for x in SEEDS]) for c in (1, 2, 3)}; q = {c: v[v.cluster.isin(keep)].sort_values(["seed", "image_id"]).reset_index(drop=True) for c, v in q.items()}
        for lev in ("fine", "coarse"):
            o = {c: (v[f"pred_{lev}"] == v[f"true_{lev}"]).astype(float) for c, v in q.items()}
            for a, b in ((1, 3), (2, 3), (1, 2)):
                assert (q[a].image_id == q[b].image_id).all(); d, lo, hi = ratio_ci(q[a].cluster, o[a] - o[b], np.ones(len(o[a]))); rows.append({"subset": lab, "falls": len(keep), "images": len(q[a]) // 3, "level": LEV[lev], "comparison": f"C{a} - C{b}", "first": o[a].mean(), "second": o[b].mean(), "difference": d, "low": lo, "high": hi})
    pd.DataFrame(rows).round(6).to_csv(OUT / "v9_posthoc_Exposure_Subset.csv", index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))
    # ------------------------------------------------------------ B3 cross-validation
    rows = []
    for cfg in ("swin", "bal"):
        p = pd.concat([D.pred(f"B4_cv5_fold{k}_{cfg}")[0].assign(fold=k) for k in range(5)])
        for name, sel in (("all falls", p.cluster != ""), ("without MIL03377", p.cluster != MIL), ("MIL03377 only", p.cluster == MIL)):
            for lev in ("fine", "coarse"):
                ok = (p[f"pred_{lev}"] == p[f"true_{lev}"]).astype(float); a, lo, hi = ratio_ci(p.cluster[sel], ok[sel], np.ones(int(sel.sum()))); rows.append({"model": cfg, "test_images_of": name, "level": LEV[lev], "images": int(sel.sum()), "accuracy": a, "low": lo, "high": hi})
    pd.DataFrame(rows).round(6).to_csv(OUT / "v9_posthoc_CV_MIL03377.csv", index=False); print("\nB cross-validation"); print(pd.DataFrame(rows).round(3).to_string(index=False))
    # ------------------------------------------------------------ B4 learning curves
    L = pd.read_csv(LC / "Fall_Learning_Curve_Results.csv"); rows = []
    for r in L.itertuples():
        full = rd(fb.V7 / f"Experiments/splits/pairing_min50_seed{r.split-1}.csv"); full = full[full.split == "train"]; nf = full.groupby("fine_label").group_id.nunique(); rare = set(nf[nf < 10].index)
        t = full if r.draw == "all" else rd(SP9 / f"{r.run[3:]}.csv").query("split == 'train'"); assert len(t) == r.training_images and t.group_id.nunique() == r.training_falls
        p = D.pred(r.run)[0]; q = p[p.true_fine.isin(rare)]; ok = (q.pred_fine == q.true_fine).astype(float); w = 1 / q.groupby("cluster").cluster.transform("size"); a, lo, hi = ratio_ci(q.cluster, ok, np.ones(len(q))); f, flo, fhi = ratio_ci(q.cluster, ok * w, w)
        com = p[~p.true_fine.isin(rare)]
        rows.append({"split": r.split, "draw": r.draw, "fraction": r.fraction_of_training_falls, "training_falls": r.training_falls, "training_images": r.training_images, "rare_types": len(rare), "falls_of_rare_types": t[t.fine_label.isin(rare)].group_id.nunique(), "falls_of_common_types": t[~t.fine_label.isin(rare)].group_id.nunique(),
                     "images_of_rare_types": int(t.fine_label.isin(rare).sum()), "images_of_MIL03377": int((t.group_id == MIL).sum()), "share_of_training_images_MIL03377": float((t.group_id == MIL).mean()), "share_of_test_images_answered_CO3.05": float((p.pred_fine == "CO3.05 Chondrite").mean()), "share_of_test_images_that_are_CO3.05": float((p.true_fine == "CO3.05 Chondrite").mean()),
                     "rare_test_images": len(q), "rare_test_falls": q.cluster.nunique(), "rare_recall_image": a, "rare_recall_image_low": lo, "rare_recall_image_high": hi, "rare_recall_fall_balanced": f, "rare_recall_fall_balanced_low": flo, "rare_recall_fall_balanced_high": fhi, "common_type_accuracy_image": float((com.pred_fine == com.true_fine).mean())})
    C = pd.DataFrame(rows); C.round(6).to_csv(LC / "v9_posthoc_Subset_Composition.csv", index=False); print("\nB learning-curve subsets"); print(C.groupby("fraction")[["training_falls", "training_images", "falls_of_rare_types", "falls_of_common_types", "share_of_training_images_MIL03377", "share_of_test_images_answered_CO3.05", "share_of_test_images_that_are_CO3.05", "rare_recall_image", "rare_recall_fall_balanced", "common_type_accuracy_image"]].mean().round(3).T.to_string())
    print("MIL03377 in every subset:", bool((C.images_of_MIL03377 == 1010).all()), "| training falls of CO3.05 per split:", [rd(fb.V7 / f"Experiments/splits/pairing_min50_seed{s}.csv").query("split == 'train' and fine_label == 'CO3.05 Chondrite'").group_id.unique().tolist() for s in range(3)])


def part_c(D, R):
    # ------------------------------------------------------------ C selective classification of the principal v9 models
    res, cur, grp = [], [], []
    for label, L_ in (("Swin", SW), ("balanced Swin", BA)):
        for lev in ("coarse", "fine"):
            parts, tabs = [], []
            for r in L_:
                zt, zv = (np.load(R / r / f"{p}_logits.npz", allow_pickle=True) for p in ("test", "val")); lab = list(zt[f"{lev}_labels"]); T = ev.fit_temperature(zv[f"{lev}_logit_mean"], zv[f"true_{lev}"])
                v, t = (s5.meteorite_table(z["image_id"], ev.softmax(z[f"{lev}_logit_mean"] / T), lab, z[f"true_{lev}"]) for z in (zv, zt)); th = s5.threshold(v, s5.TARGET[lev])
                if not np.isfinite(th): print("no operating point on validation:", label, LEV[lev], r, "best validation accuracy with >= 20 meteorites answered:", round(best(v), 3))
                parts.append((t, th)); tabs.append(t.assign(kept=t.conf >= th, ok=t.pred == t.true, run=r))
            for fbal in (False, True):
                w = "fall-balanced" if fbal else "meteorite"; sc, gr = s5.boot_stats(parts, fbal); vp = [p for p in parts if np.isfinite(p[1])]
                if len(vp) < len(parts): so, _ = s5.boot_stats(vp, fbal); sc.update({k: so[k] for k in so if k.endswith("operating_point")})
                for k, a in sc.items(): res.append({"model": label, "level": LEV[lev], "weighting": w, "metric": k, "value": a[0], "low": ev.ci(a[1:])[0], "high": ev.ci(a[1:])[1], "target_on_validation": s5.TARGET[lev], "runs": len(L_), "runs_with_operating_point": len(vp)})
                for j, g in enumerate(s5.GRID): lo, hi = ev.ci(gr[1:, j]); cur.append({"model": label, "level": LEV[lev], "weighting": w, "coverage": g, "accuracy": gr[0, j], "low": lo, "high": hi, "risk": 1 - gr[0, j], "risk_low": 1 - hi, "risk_high": 1 - lo})
            A = pd.concat([t for t in tabs if t.kept.any()]); ns = len(vp) / 3; key = A.true.map(s5.G) if lev == "fine" else A.true
            for k, g in A.groupby(key):
                wa, wl, wh = ratio_ci(g.fall, (~g.kept).astype(float), np.ones(len(g))); kk = g[g.kept]; aa = ratio_ci(kk.fall, kk.ok.astype(float), np.ones(len(kk)))
                grp.append({"model": label, "level": LEV[lev], "true_broad_group": k, "meteorites_mean_per_seed": len(g) / ns, "falls": g.fall.nunique(), "withheld": wa, "withheld_low": wl, "withheld_high": wh, "accuracy_all": g.ok.mean(), "accuracy_answered": aa[0], "accuracy_answered_low": aa[1], "accuracy_answered_high": aa[2], "answered_mean_per_seed": len(kk) / ns})
    pd.DataFrame(res).round(6).to_csv(OUT / "v9_Selective_Results.csv", index=False); pd.DataFrame(cur).round(6).to_csv(OUT / "v9_Selective_Curves.csv", index=False); pd.DataFrame(grp).round(6).to_csv(OUT / "v9_Selective_By_Group.csv", index=False)
    print("\nC selective"); print(pd.DataFrame(res).round(3).to_string(index=False)); print(pd.DataFrame(grp).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
