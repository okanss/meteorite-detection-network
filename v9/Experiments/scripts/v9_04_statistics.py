#!/usr/bin/env python3
"""v9 brief, item 7: one table of the principal statistical comparisons, with
  effect size; unadjusted 95% bootstrap interval and P (paired bootstrap of falls); Holm-adjusted P (family x unit x metric);
  a Bonferroni-adjusted (simultaneous) interval at level 1 - 0.05/m for the m comparisons of the Holm group;
  a fall-aware permutation P: under the null hypothesis the two models are exchangeable within a recorded fall, so the predictions of
  whole falls are swapped between the two models (10,000 random swaps; a fall that occurs in several splits is swapped in all of them);
  and the exact McNemar test per meteorite, kept as a secondary analysis because it treats meteorites of one fall as independent.
Units: image, meteorite, fall-balanced meteorite (Fall_Balanced_Evaluation.py). Families A, B, I (v7) and K, X (v8) as before.
Older comparison families that v9 does not recompute (v7 C-H, v8 J) are appended from their result tables with the same columns,
marked by 'source'.
Output: v9/Statistical_Analysis/Statistical_Comparisons.csv"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("fb", HERE / "Fall_Balanced_Evaluation.py"); fb = importlib.util.module_from_spec(_s); _s.loader.exec_module(fb)
ev, B = fb.ev, fb.B; OUT = fb.V9 / "Statistical_Analysis"; NP = 10_000


def fall_counts(t, ix, labels):
    return fb.wcounts(t, ix, labels)


def perm_p(D, xr, yr, lev, unit):
    """two-sided permutation P for accuracy and macro-F1, swapping whole falls between the models (same swap of a fall in every split)"""
    tx = [fb.table(D, r, lev, unit) for r in xr]; ty = [fb.table(D, r, lev, unit) for r in yr]
    falls = sorted(set().union(*[set(t.fall) for t in tx])); ix = {f: i for i, f in enumerate(falls)}
    S = np.random.default_rng(7).integers(0, 2, size=(NP, len(falls))).astype(float); obs, null = {}, {k: [] for k in ("accuracy", "macro_f1")}
    stat_obs = {"accuracy": 0.0, "macro_f1": 0.0}; stat_null = {"accuracy": np.zeros(NP), "macro_f1": np.zeros(NP)}
    for a, b in zip(tx, ty):
        a = a.set_index(a.columns[0] if "meteorite" in a.columns else a.index).sort_index(); b = b.set_index(b.columns[0] if "meteorite" in b.columns else b.index).sort_index()
        assert (a.true.values == b.true.values).all() and (a.fall.values == b.fall.values).all()
        labels = sorted(set(a.true)); Ax, Tx, Qx = fall_counts(a.reset_index(drop=True), ix, labels); Ay, _, Qy = fall_counts(b.reset_index(drop=True), ix, labels)
        sx, sy = fb.scores(Ax.sum(0), Tx.sum(0), Qx.sum(0)), fb.scores(Ay.sum(0), Tx.sum(0), Qy.sum(0))
        px = fb.scores((1 - S) @ Ax + S @ Ay, np.ones((NP, 1)) * Tx.sum(0), (1 - S) @ Qx + S @ Qy); py = fb.scores(S @ Ax + (1 - S) @ Ay, np.ones((NP, 1)) * Tx.sum(0), S @ Qx + (1 - S) @ Qy)
        for k in stat_obs: stat_obs[k] += (sx[k] - sy[k]) / len(tx); stat_null[k] += (px[k] - py[k]) / len(tx)
    return {k: float((np.sum(np.abs(stat_null[k]) >= abs(stat_obs[k]) - 1e-12) + 1) / (NP + 1)) for k in stat_obs}


def main():
    D = fb.v803.Data8(fb.RUNS7, fb.V7, fb.V8FILES); D.v2 = fb.PROJ / "runpod_results/E1_vlm_fine/answers_scored.csv"
    C = pd.read_csv(OUT / "Fall_Balanced_Statistical_Comparisons.csv"); rows = []
    for fam, text, x, y, levs, sp in fb.COMPARISONS:
        k_ = None if sp == "all" else int(sp[1]) - 1; xr = [r for r in fb.MODELS[x][1] if r] if sp == "all" else [fb.MODELS[x][1][k_]]; yr = fb.MODELS[y][1] if sp == "all" else [fb.MODELS[y][1][k_]]
        for lev in levs:
            for unit in fb.UNITS:
                p = perm_p(D, xr, yr, lev, unit); (dx, _), (dy, _) = fb.dist(D, xr, lev, unit), fb.dist(D, yr, lev, unit)
                for k in ("accuracy", "macro_f1"):
                    sel = C[(C.family == fam) & (C.comparison == text) & (C.splits == ("three-split mean" if sp == "all" else f"split {sp[1]}")) & (C.level == fb.LEV[lev]) & (C.unit == unit) & (C.metric == k)]; assert len(sel) == 1
                    r = sel.iloc[0].to_dict(); m = int(r["comparisons_in_holm_group"]); d = dx[k][1] - dy[k][1]; lo, hi = ev.ci(d, 1 - 0.05 / m)
                    r.update({"low_bonferroni": lo, "high_bonferroni": hi, "p_permutation_falls": p[k], "source": "v9 recomputed (Fall_Balanced_Evaluation.py)"}); rows.append(r)
    R = pd.DataFrame(rows)
    # older families, same columns (not recomputed in v9)
    S7 = pd.read_csv(fb.V7 / "Statistical_Analysis.csv"); S7 = S7[~S7.family.str.startswith(("A ", "B ", "I "))]
    S7 = S7.assign(splits=S7.splits.map(lambda n: "three-split mean" if n == 3 else "split 1"), low_unadjusted=S7.low, high_unadjusted=S7.high, p_unadjusted=S7.p_bootstrap, source="v7 Statistical_Analysis.csv",
                   comparisons_in_holm_group=S7.groupby(["family", "unit", "metric"]).p_bootstrap.transform("size"), correction="Holm within family x unit x metric")
    J = pd.read_csv(fb.V8 / "Experiments/analysis_v8/v8_Statistical_Analysis.csv")
    J = J.assign(comparison=J.technique + " - " + J.reference, splits="split 1", first=J.technique_value, second=J.reference_value, low_unadjusted=J.low, high_unadjusted=J.high, p_unadjusted=J.p_bootstrap,
                 source="v8 v8_Statistical_Analysis.csv", correction="Holm within family x unit x metric")
    keep = list(R.columns)
    out = pd.concat([R, S7.reindex(columns=keep), J.reindex(columns=keep)], ignore_index=True); out.round(7).to_csv(OUT / "Statistical_Comparisons.csv", index=False)
    show = R[(R.level == "type") & (R.metric == "accuracy")][["comparison", "splits", "unit", "difference", "low_unadjusted", "high_unadjusted", "low_bonferroni", "high_bonferroni", "p_unadjusted", "p_permutation_falls", "p_holm"]]
    print(show.round(3).to_string(index=False)); print("rows:", len(out), "| recomputed:", len(R))
    a = R[["p_unadjusted", "p_permutation_falls"]]; print("bootstrap vs permutation P, rank correlation:", round(a.corr(method="spearman").iloc[0, 1], 3))
    flips = R[(R.p_unadjusted < .05) != (R.p_permutation_falls < .05)]; print("comparisons where bootstrap and permutation disagree at 0.05 (unadjusted):", len(flips)); print(flips[["comparison", "splits", "level", "unit", "metric", "p_unadjusted", "p_permutation_falls"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
