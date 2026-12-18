#!/usr/bin/env python3
"""Three-split comparison of the combined models, the CM2 check, and the two deliverable tables
(Experiment_Results.csv, Statistical_Analysis.csv). Reads only saved outputs of scripts 10, 12, 13."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent; A = H.parent / "analysis"; ROOT = H.parent.parent
sys.path.insert(0, str(H)); import v7eval as ev  # noqa: E402
spec = importlib.util.spec_from_file_location("st", H / "13_statistics.py"); st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
B = 10_000


def three(frames, cols, true):
    falls = sorted(set().union(*[set(f.group_id) for f in frames])); ix = {f: i for i, f in enumerate(falls)}; n = len(falls)
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B).astype(float); res = {}
    for c in cols:
        pt, ds = [], []
        for f in frames:
            lab = sorted(set(f[true])); X = st.counts(f[true], f[c], f.group_id, ix, lab); pt.append(st.scores(*[x.sum(0) for x in X])); ds.append(st.scores(*[W @ x for x in X]))
        res[c] = {k: (np.mean([p[k] for p in pt]), np.mean([d[k] for d in ds], axis=0), [p[k] for p in pt]) for k in ("accuracy", "macro_f1")}
    return res


rows, comp = [], []
F = [pd.read_csv(A / f"combine_improved_seed{s}/test_meteorite_predictions.csv", dtype=str, keep_default_na=False) for s in range(3)]
G = [pd.read_csv(A / f"combine_seed{s}/test_meteorite_predictions.csv", dtype=str, keep_default_na=False) for s in range(3)]
for s in range(3):
    assert (F[s].meteorite_id == G[s].meteorite_id).all()
    for l in ("fine", "coarse"):
        F[s][f"{l}_combined_with_balanced"] = F[s][f"{l}_combined"]; F[s][f"{l}_combined"] = G[s][f"{l}_combined"]
for l, lv in (("fine", "type"), ("coarse", "group")):
    names = ["densenet", "swin_patch", "swin_whole", "swin_improved", "combined", "combined_with_balanced"]; r = three(F, [f"{l}_{n}" for n in names], f"{l}_label")
    for n in names:
        d = {"level": lv, "system": n, "unit": "meteorite, all images"}
        for k, v in r[f"{l}_{n}"].items():
            lo, hi = ev.ci(v[1]); d.update({k: v[0], f"{k}_low": lo, f"{k}_high": hi, f"{k}_per_split": " / ".join(f"{x:.3f}" for x in v[2])})
        rows.append(d)
    for x, y in (("combined", "swin_whole"), ("combined", "swin_patch"), ("combined_with_balanced", "swin_whole"), ("combined_with_balanced", "swin_improved")):
        for k in ("accuracy", "macro_f1"):
            p, q = r[f"{l}_{x}"][k], r[f"{l}_{y}"][k]; d = p[1] - q[1]; lo, hi = ev.ci(d)
            comp.append({"family": "F combined models, per meteorite (three splits)", "comparison": f"{x} - {y}", "level": lv, "unit": "meteorite", "metric": k, "first": p[0], "second": q[0], "difference": p[0] - q[0], "low": lo, "high": hi,
                         "p_bootstrap": float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 2 / B)), "splits": 3, "difference_per_split": " / ".join(f"{i-j:+.3f}" for i, j in zip(p[2], q[2]))})
R = pd.DataFrame(rows).round(7); C = pd.DataFrame(comp)
for m, i in C.groupby("metric").groups.items():
    C.loc[i, "p_holm"] = ev.holm(C.loc[i, "p_bootstrap"])
R.to_csv(A / "stats/Combined_Three_Splits.csv", index=False)
pd.set_option("display.width", 230); print(R.to_string(index=False)); print(C[["comparison", "level", "metric", "first", "second", "difference", "low", "high", "p_holm", "difference_per_split"]].round(3).to_string(index=False))

E = pd.read_csv(A / "stats/Experiment_Results.csv"); E.insert(0, "source", "13_statistics.py")
Hy = pd.read_csv(A / "hybrid/test_scores.csv"); Hy = Hy.assign(source="12_hybrid_rule.py", run="hybrid_" + Hy.swin + "_" + Hy.rule, model="VLM + Swin (" + Hy.swin + ") rule: " + Hy.rule, split="fall-disjoint 1", training_images="labels hidden", test_images="labels hidden", level="type", unit="image").rename(columns={"acc_low": "accuracy_low", "acc_high": "accuracy_high", "f1_low": "macro_f1_low", "f1_high": "macro_f1_high"})
Hy = Hy[~Hy.rule.isin(["vlm", "swin"])]
E = pd.concat([E, Hy[[c for c in Hy if c in E.columns or c == "chosen_on_validation"]]]); E.to_csv(ROOT / "Experiment_Results.csv", index=False)
T = pd.read_csv(A / "stats/Statistical_Analysis.csv"); Hc = pd.read_csv(A / "hybrid/test_comparisons.csv")
Hc = pd.DataFrame({"family": "G hybrid rule (split 1)", "comparison": Hc.comparison + ", Swin " + Hc.swin, "level": "type", "unit": "image", "metric": Hc.metric, "difference": Hc["diff"], "low": Hc.ci_low, "high": Hc.ci_high, "p_bootstrap": Hc.p_bootstrap, "p_holm": Hc.p_holm, "splits": 1})
pd.concat([T, C, Hc]).round(7).to_csv(ROOT / "Statistical_Analysis.csv", index=False)

D = st.Data(H.parent / "results_20261218/runs", ROOT, ROOT.parent / "runpod_results/E1_vlm_fine/answers_scored.csv")
for n, runs in (("whole image", st.WHOLE), ("balanced", st.FINAL), ("patches", st.PATCH)):
    v = []
    for r in runs:
        p = D.pred(r)[0]; q = p[p.true_fine != "CM2 Chondrite"]; v.append((len(q) / len(p), (p.pred_fine == p.true_fine).mean(), (q.pred_fine == q.true_fine).mean()))
    print(n, "share not CM2 %.3f | accuracy all %.3f | without CM2 %.3f" % tuple(np.mean(v, axis=0)))
print(len(E), "rows in Experiment_Results.csv;", len(pd.read_csv(ROOT / "Statistical_Analysis.csv")), "in Statistical_Analysis.csv")
