#!/usr/bin/env python3
"""v8 confirmation on three splits (V8_Protocol.md, "Confirmation on splits 2 and 3"), CPU only, on the saved test probabilities.

The technique chosen on split-1 validation (T2: probe on the features of the v7 VLM recipe, fused with Swin at the weight chosen on
validation) was repeated on splits 2 and 3 (queue phase v8d) and is compared with the whole-image Swin model of the same split.

1. Scores of every system on each split and averaged over the three splits (type and group, accuracy and macro-F1, per image and
   per meteorite), 95 % intervals from 10,000 bootstrap resamples of falls. Three-split averages apply one resample of falls to
   all three test sets at once, because the test sets share falls (the machinery of scripts/13_statistics.py, unchanged).
2. Family K, the confirmation: chosen system - Swin on split 2 and on split 3, type and group; paired bootstrap of falls, exact
   McNemar test per meteorite, Holm correction within the family per unit and metric (2 splits x 2 levels = 4 comparisons).
   The protocol did not fix the correction for the confirmation; this grouping follows family J (same rules) and was set when
   the point estimates of splits 2 and 3 were already known (they were read from Drive). Rows with Holm over all six
   comparisons (splits 2, 3 and the three-split average) are added as a check that the conclusion does not depend on it.
3. Summary: chosen system - Swin averaged over the three splits (split 1 is where the system was chosen, so this is not a
   confirmation by itself).
4. Exploratory (not in the protocol's tests): the probe on the original model's features + Swin (T2, run on all three splits in
   v8a) against Swin and against the chosen system. Uncorrected P only.

As in v7 and v8_03: the group of a VLM-based system is the group of its type answer; Swin uses its own group head, and its
answer per meteorite is the mean of its untempered probabilities.

    python3 scripts/v8_04_confirmation.py --v8runs results_20261220_0531/runs \
        --v7runs ../../Revision_v7/Experiments/results_20261218/runs --root ../../Revision_v7 --out analysis_v8
    (in the GitHub repository: ../../v7 instead of ../../Revision_v7)
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("v803", HERE / "v8_03_statistics.py"); v803 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(v803)
st, ev, B = v803.st, v803.ev, v803.B
SWIN = st.WHOLE                                              # S_resizeA_masked_B0, I_basetest_s1, I_basetest_s2
# family: (label, probabilities file per split relative to --v8runs, saved scores file per split, row of the saved scores)
SYS = {
    "chosen": ("T2: probe on features of the v7 VLM recipe + Swin (chosen)",
               ["T2_probe_v7tuned/test_probs_fused_split0.npz", "T2_probe_v7tuned_seed1/test_probs_fused_split1.npz", "T2_probe_v7tuned_seed2/test_probs_fused_split2.npz"],
               ["T2_probe_v7tuned/test_scores.csv", "T2_probe_v7tuned_seed1/test_scores.csv", "T2_probe_v7tuned_seed2/test_scores.csv"], "probe + Swin"),
    "probe": ("T2: probe on features of the v7 VLM recipe, alone",
              ["T2_probe_v7tuned/test_probs_split0.npz", "T2_probe_v7tuned_seed1/test_probs_split1.npz", "T2_probe_v7tuned_seed2/test_probs_split2.npz"],
              ["T2_probe_v7tuned/test_scores.csv", "T2_probe_v7tuned_seed1/test_scores.csv", "T2_probe_v7tuned_seed2/test_scores.csv"], "probe"),
    "base": ("T2: probe on original-model features + Swin (exploratory)",
             [f"T2_probe_base/test_probs_fused_split{s}.npz" for s in range(3)], ["T2_probe_base/test_scores.csv"] * 3, "probe + Swin"),
}
LEV = {"fine": "type", "coarse": "group"}
SPLIT = {0: "split 1", 1: "split 2", 2: "split 3"}


def names(fam):
    return SWIN if fam == "swin" else [f"{fam}_s{s}" for s in range(3)]


def describe(D, v8runs, v7res):
    rows = []
    for fam in ("swin", *SYS):
        label = "Swin, whole image (reference)" if fam == "swin" else SYS[fam][0]
        for which, ns in [*((SPLIT[s], [names(fam)[s]]) for s in range(3)), ("three-split average", names(fam))]:
            for lev in ("fine", "coarse"):
                for unit in ("image", "meteorite"):
                    d = st.dist(D, ns, lev, unit); r = {"system": fam, "label": label, "split": which, "level": LEV[lev], "unit": unit}
                    for k in ("accuracy", "macro_f1"):
                        r[k] = d[k][0]; r[f"{k}_low"], r[f"{k}_high"] = ev.ci(d[k][1])
                    if which == "three-split average":
                        r["per_split"] = " / ".join(f"{x:.4f}" for x in d["accuracy"][2])
                    elif fam == "swin":                       # must equal the v7 table, made by the same code
                        v = v7res[(v7res.run == ns[0]) & (v7res.level == LEV[lev]) & (v7res.unit == unit)].iloc[0]
                        for k in ("accuracy", "accuracy_low", "accuracy_high", "macro_f1", "macro_f1_low", "macro_f1_high"):
                            assert abs(r[k] - v[k]) < 2e-6, (ns, lev, unit, k, r[k], v[k])
                    else:                                     # must equal the scores written on Colab
                        s = int(ns[0][-1]); t = pd.read_csv(v8runs / SYS[fam][2][s]); t = t[(t.system == SYS[fam][3]) & (t.split == s)]
                        assert len(t) == 1, (fam, s); t = t.iloc[0]
                        for k, col in (("accuracy", f"{LEV[lev]}_accuracy_{unit}"), ("macro_f1", f"{LEV[lev]}_f1_{unit}")):
                            if col in t.index:
                                assert abs(r[k] - float(t[col])) < 2e-5, (fam, s, lev, unit, k, r[k], t[col])
                    rows.append(r)
    return pd.DataFrame(rows)


def compare(D, part, xs, ys, text):
    """paired bootstrap of falls (same resamples for both, and for all splits when averaged) and McNemar per split"""
    rows = []
    for lev in ("fine", "coarse"):
        for unit in ("image", "meteorite"):
            for x, y in zip(xs, ys):
                assert set(D.pred(x)[0].image_id) == set(D.pred(y)[0].image_id), (x, y)
            dx, dy = st.dist(D, xs, lev, unit), st.dist(D, ys, lev, unit)
            mc = []
            if unit == "meteorite":
                for x, y in zip(xs, ys):
                    p, q = D.meteorite(x, lev), D.meteorite(y, lev)
                    mc.append(ev.mcnemar_exact((p.pred == p[f"true_{lev}"]).values, (q.pred == q[f"true_{lev}"]).reindex(p.index).values))
            for k in ("accuracy", "macro_f1"):
                d = dx[k][1] - dy[k][1]; lo, hi = ev.ci(d)
                r = {"part": part, "comparison": text, "splits": "+".join(SPLIT[int(x[-1])].split()[1] for x in xs) if not xs[0].startswith(("S_", "I_")) else "",
                     "level": LEV[lev], "unit": unit, "metric": k, "first": dx[k][0], "second": dy[k][0], "difference": dx[k][0] - dy[k][0], "low": lo, "high": hi,
                     "p_bootstrap": float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 2 / B))}
                if k == "accuracy":
                    r["cohens_h"] = ev.cohens_h(dx[k][0], dy[k][0])
                    if mc:
                        r["mcnemar_first_only / second_only / p, per split"] = "; ".join(f"{m['a_only_correct']}/{m['b_only_correct']}/{m['p_mcnemar_exact']:.3g}" for m in mc)
                rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    for x in ("--v8runs", "--v7runs", "--root", "--out"):
        ap.add_argument(x, required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); v8 = Path(a.v8runs)
    files = {f"{fam}_s{s}": v8 / SYS[fam][1][s] for fam in SYS for s in range(3)}
    D = v803.Data8(Path(a.v7runs), Path(a.root), files)
    v7res = pd.read_csv(Path(a.root) / "Experiments/analysis/stats/Experiment_Results.csv")

    E = describe(D, v8, v7res); E.round(7).to_csv(out / "v8_Confirmation_Results.csv", index=False)
    print("all point estimates equal the saved scores (v8 systems: Colab test_scores.csv; Swin: v7 Experiment_Results.csv, intervals included)")
    T = E[E.level == "type"].pivot_table(index=["system", "split"], columns="unit", values=["accuracy", "macro_f1"], sort=False)
    print(T.round(3).to_string())

    C = names("chosen"); Bs = names("base"); rows = []
    for s in (1, 2):                                               # family K: the confirmation proper
        rows += compare(D, "K confirmation", [C[s]], [SWIN[s]], "chosen - Swin")
    rows += compare(D, "summary, three splits", C, SWIN, "chosen - Swin")
    for s in range(3):
        rows += compare(D, "exploratory", [Bs[s]], [SWIN[s]], "original-model probe + Swin - Swin")
        rows += compare(D, "exploratory", [C[s]], [Bs[s]], "chosen - original-model probe + Swin")
    rows += compare(D, "exploratory", Bs, SWIN, "original-model probe + Swin - Swin")
    rows += compare(D, "exploratory", C, Bs, "chosen - original-model probe + Swin")
    rows += compare(D, "exploratory", [C[0]], [SWIN[0]], "chosen - Swin")   # split 1, where the system was chosen (as in family J)
    R = pd.DataFrame(rows); R["p_holm"] = np.nan; R["p_holm_with_average"] = np.nan
    K = R.part == "K confirmation"
    for _, ix in R[K].groupby(["unit", "metric"]).groups.items():
        R.loc[ix, "p_holm"] = ev.holm(R.loc[ix, "p_bootstrap"])
    KA = K | (R.part == "summary, three splits")
    for _, ix in R[KA].groupby(["unit", "metric"]).groups.items():
        R.loc[ix, "p_holm_with_average"] = ev.holm(R.loc[ix, "p_bootstrap"])
    R.round(7).to_csv(out / "v8_Confirmation_Statistics.csv", index=False)
    cols = ["part", "comparison", "splits", "level", "unit", "metric", "first", "second", "difference", "low", "high", "p_bootstrap", "p_holm", "p_holm_with_average"]
    print("\nfamily K and the three-split summary"); print(R[KA][cols].round(3).to_string(index=False))
    print("\nper meteorite, accuracy, McNemar"); print(R[(R.unit == "meteorite") & (R.metric == "accuracy")][["part", "comparison", "splits", "level", "difference", "mcnemar_first_only / second_only / p, per split"]].round(3).to_string(index=False))
    print("\nexploratory"); print(R[R.part == "exploratory"][cols[1:-2]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
