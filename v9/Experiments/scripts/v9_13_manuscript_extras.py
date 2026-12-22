#!/usr/bin/env python3
"""Tables that the v9 manuscript needs for the principal models (B1: 3 fall-disjoint splits x 3 seeds) and that no earlier script wrote.
Existing predictions only; nothing is trained or chosen on test data (temperatures are fitted on the validation images).
  v9_Calibration_Results.csv   ECE, Brier, NLL per run, per image, before and after temperature scaling
  v9_Reliability_Bins.csv      reliability diagram bins, nine runs pooled
  v9_Illumination.csv          accuracy by illumination, all images and the same meteorites under PPL, XPL and RL (rules of v7 14_reliability.py)
  v9_Per_Type_Results.csv      images, meteorites, falls, recall (95% interval over falls), precision per type
  v9_Partition_Audit.csv       sizes, percentages and overlaps of every partition (Table 1)
  v9_Manuscript_Counts.json    single numbers quoted in the text
Run from v9:  python3 Experiments/scripts/v9_13_manuscript_extras.py"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; sp = importlib.util.spec_from_file_location("s11", HERE / "v9_11_followup.py"); s11 = importlib.util.module_from_spec(sp); sp.loader.exec_module(s11)
ev, OUT, ratio_ci, SW, BA = s11.ev, s11.OUT, s11.ratio_ci, s11.SW, s11.BA; V9 = s11.V9; RUNS = V9 / "Experiments/results_20261221_1949/runs"; LEV = {"coarse": "group", "fine": "type"}
M = pd.read_csv(V9.parent / "v7/Split_Manifest.csv", dtype=str, keep_default_na=False); M50 = M[M.subset == "min50"]; BEN = M50[M50.excluded_reason == ""]; IX = M.set_index("image_id")


def preds(runs):
    X = []
    for r in runs:
        p = pd.read_csv(RUNS / r / "test_predictions.csv", dtype=str, keep_default_na=False); p.columns = [c.replace("_label", "") for c in p.columns]; X.append(p.assign(run=r, split=int(r.split("_")[2][1]), seed=r[-2:]))
    X = pd.concat(X, ignore_index=True); X["meteorite"] = X.image_id.map(IX.meteorite_id); X["fall"] = X.image_id.map(IX.fall_group_id); X["light"] = X.image_id.map(IX.illumination)
    for l in LEV: X[f"ok_{l}"] = (X[f"pred_{l}"] == X[f"true_{l}"]).astype(float)
    return X


P = {"Swin": preds(SW), "balanced Swin": preds(BA)}
# ------------------------------------------------------------------ calibration
cal, pool = [], {}
for name, runs in (("Swin", SW), ("balanced Swin", BA)):
    for r in runs:
        zt, zv = (np.load(RUNS / r / f"{q}_logits.npz", allow_pickle=True) for q in ("test", "val"))
        for l in LEV:
            T = ev.fit_temperature(zv[f"{l}_logit_mean"], zv[f"true_{l}"]); y = zt[f"true_{l}"]
            for lab, t in (("before", 1.0), ("after", T)):
                Q = ev.softmax(zt[f"{l}_logit_mean"] / t); cal.append({"model": name, "level": LEV[l], "run": r, "temperature": lab, "T": t, **ev.calibration(Q, y)}); pool.setdefault((name, LEV[l], lab), []).append(np.c_[Q.max(1), Q.argmax(1) == y])
pd.DataFrame(cal).round(6).to_csv(OUT / "v9_Calibration_Results.csv", index=False); bins = []
for (n, l, t), v in pool.items():
    v = np.concatenate(v); b = np.clip((v[:, 0] * 10).astype(int), 0, 9)
    for k in range(10):
        if (b == k).any(): bins.append({"model": n, "level": l, "temperature": t, "bin": f"{k/10:.1f}-{(k+1)/10:.1f}", "predictions": int((b == k).sum()), "mean_confidence": v[b == k, 0].mean(), "accuracy": v[b == k, 1].mean()})
pd.DataFrame(bins).round(6).to_csv(OUT / "v9_Reliability_Bins.csv", index=False)
# ------------------------------------------------------------------ illumination (seeds averaged first, then splits pooled)
rows = []
for name, X in P.items():
    A = X.groupby(["split", "image_id"]).agg(meteorite=("meteorite", "first"), fall=("fall", "first"), light=("light", "first"), coarse=("ok_coarse", "mean"), fine=("ok_fine", "mean")).reset_index(); A["key"] = A.meteorite + "|" + A.split.astype(str)
    has = A.groupby("key").light.agg(set); full = set(has[has.map(lambda z: {"PPL", "XPL", "RL"} <= z)].index)
    for l in LEV:
        for g in ("PPL", "XPL", "RL"): q = A[A.light == g]; v = ratio_ci(q.fall, q[l], np.ones(len(q))); rows.append([name, LEV[l], "all images", g, len(q), *v])
        m = A[A.key.isin(full)].groupby(["key", "light"])[l].mean().unstack(); f = A.groupby("key").fall.first().reindex(m.index)
        for g in ("PPL", "XPL", "RL"): rows.append([name, LEV[l], "same meteorites", g, len(m), *ratio_ci(f, m[g], np.ones(len(m)))])
        for a, b in (("XPL", "PPL"), ("XPL", "RL"), ("PPL", "RL")): rows.append([name, LEV[l], "same meteorites, difference", f"{a} - {b}", len(m), *ratio_ci(f, m[a] - m[b], np.ones(len(m)))])
    print(name, "meteorites with all three lights (cases over three splits):", len(m), "falls", f.nunique())
pd.DataFrame(rows, columns=["model", "level", "set", "light", "n", "accuracy", "low", "high"]).round(6).to_csv(OUT / "v9_Illumination.csv", index=False)
# ------------------------------------------------------------------ per type
tf = pd.concat([BEN[BEN[f"fall_disjoint_seed{s}"] == "train"].groupby("fine_label").fall_group_id.nunique() for s in range(3)], axis=1).mean(axis=1); rows = []
for (g, t), d in BEN.groupby(["coarse_label", "fine_label"]):
    r = {"broad_group": g, "type": t, "images": len(d), "meteorites": d.meteorite_id.nunique(), "recorded_falls": d.fall_group_id.nunique(), "share_of_largest_fall": d.fall_group_id.value_counts().iloc[0] / len(d), "training_falls_mean": tf[t]}
    for n, X in P.items():
        k = "swin" if n == "Swin" else "balanced"; q = X[X.true_fine == t]; w = X[X.pred_fine == t]; v = ratio_ci(q.fall, q.ok_fine, np.ones(len(q)))
        r.update({"test_images_three_splits": len(q) // 3, "test_falls": q.fall.nunique(), f"recall_{k}": v[0], f"recall_{k}_low": v[1], f"recall_{k}_high": v[2], f"precision_{k}": w.ok_fine.mean() if len(w) else np.nan})
    rows.append(r)
PT = pd.DataFrame(rows).sort_values(["broad_group", "images"], ascending=[True, False]); PT.round(6).to_csv(OUT / "v9_Per_Type_Results.csv", index=False)
# ------------------------------------------------------------------ partitions
rows = []
for n, c, D in [("Image-level", "protocolA_min50_split", M50)] + [(f"Meteorite-disjoint {s+1}", f"meteorite_disjoint_seed{s}", BEN) for s in range(3)] + [(f"Fall-disjoint {s+1}", f"fall_disjoint_seed{s}", BEN) for s in range(3)]:
    g = {k: D[D[c] == k] for k in ("train", "val", "test")}; N = sum(map(len, g.values())); te, tr = g["test"], g["train"]; r = {"split": n, "images": N}
    for k, x in g.items(): r.update({f"{k}_images": len(x), f"{k}_percent": 100 * len(x) / N, f"{k}_meteorites": x.meteorite_id.nunique(), f"{k}_falls": x.fall_group_id.nunique()})
    r.update({"test_images_with_meteorite_in_training": te.meteorite_id.isin(set(tr.meteorite_id)).mean(), "test_images_with_fall_in_training": te.fall_group_id.isin(set(tr.fall_group_id)).mean(), "test_meteorites_with_fall_in_training": te.drop_duplicates("meteorite_id").fall_group_id.isin(set(tr.fall_group_id)).mean()}); rows.append(r)
PA = pd.DataFrame(rows); PA.round(6).to_csv(OUT / "v9_Partition_Audit.csv", index=False)
# ------------------------------------------------------------------ single numbers
S = P["Swin"]; B = P["balanced Swin"]; run_mean = lambda X, q=None, c="ok_fine": float((X if q is None else X[q]).groupby("run")[c].mean().mean()); one = lambda X: X.groupby(["run", "meteorite"]).first()
C = {"group_recall_swin": {g: float(d.ok_coarse.mean()) for g, d in S.groupby("true_coarse")}, "group_recall_balanced": {g: float(d.ok_coarse.mean()) for g, d in B.groupby("true_coarse")},
     "always_carbonaceous_image": run_mean(S.assign(z=(S.true_coarse == "Carbonaceous Chondrites").astype(float)), None, "z"), "always_carbonaceous_meteorite": float((one(S).true_coarse == "Carbonaceous Chondrites").groupby("run").mean().mean()),
     "cm2_share_of_test_images": float((S.true_fine == "CM2 Chondrite").mean()), "type_accuracy_image_without_CM2_swin": run_mean(S, S.true_fine != "CM2 Chondrite"), "type_accuracy_image_without_CM2_balanced": run_mean(B, B.true_fine != "CM2 Chondrite"),
     "types_recall_below_half_swin": int((PT.recall_swin < .5).sum()), "types_recall_below_half_balanced": int((PT.recall_balanced < .5).sum()), "types_never_recognized_swin": PT[PT.recall_swin == 0].type.tolist(), "types_never_recognized_balanced": PT[PT.recall_balanced == 0].type.tolist(),
     "types_recall_below_5pct_swin": PT[PT.recall_swin < .05].type.tolist(), "types_over_half_from_one_fall": int((PT.share_of_largest_fall > .5).sum()), "types_with_fewer_than_10_training_falls": int((tf < 10).sum()),
     "wrong_type_answers_in_right_group_swin": float((S[S.ok_fine == 0].pred_fine.map(M50.drop_duplicates("fine_label").set_index("fine_label").coarse_label) == S[S.ok_fine == 0].true_coarse).mean()), "wrong_type_answers_swin": int((S.ok_fine == 0).sum())}
(OUT / "v9_Manuscript_Counts.json").write_text(json.dumps(C, indent=1)); print(json.dumps(C, indent=1)); print(PA.round(3).T.to_string())
print(pd.DataFrame(cal).groupby(["model", "level", "temperature"])[["T", "ece", "brier", "nll"]].mean().round(3)); I = pd.read_csv(OUT / "v9_Illumination.csv"); print(I[I["set"] != "all images"].round(3).to_string(index=False)); print(PT[["type", "images", "recorded_falls", "training_falls_mean", "recall_swin", "recall_swin_low", "recall_swin_high", "recall_balanced", "precision_swin"]].round(2).to_string(index=False))
