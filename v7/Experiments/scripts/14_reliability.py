#!/usr/bin/env python3
"""Calibration, training falls per type, light type, selective classification, and the shared-fall share of the
meteorite-disjoint score. Saved predictions only, no GPU. Intervals: 95 %, 10,000 resamples of falls (see 13_statistics.py)."""
import argparse
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import v7eval as ev  # noqa: E402
spec = importlib.util.spec_from_file_location("st", H / "13_statistics.py"); st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
warnings.filterwarnings("ignore")
SYS = {"Swin, patches": st.PATCH, "Swin, whole image": st.WHOLE, "Swin, whole image, balanced": st.FINAL}


def ratio_ci(num, den, falls, B=10_000):
    """weighted mean num/den per fall, resampling falls (falls of several splits share one resample)"""
    c, u = pd.factorize(pd.Series(falls)); k = len(u); W = np.random.default_rng(0).multinomial(k, np.full(k, 1 / k), size=B).astype(float)
    n, d = np.bincount(c, num, k), np.bincount(c, den, k); r = (W @ n) / np.maximum(W @ d, 1e-12); r = r[(W @ d) > 0]
    return (float(np.sum(num) / np.sum(den)), *ev.ci(r))


def main():
    ap = argparse.ArgumentParser()
    for x in ("--runs", "--root", "--v2", "--splits", "--out"):
        ap.add_argument(x, required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); D = st.Data(Path(a.runs), Path(a.root), Path(a.v2)); pd.set_option("display.width", 220)
    S = [pd.read_csv(Path(a.splits) / f"pairing_min50_seed{s}.csv", dtype=str, keep_default_na=False) for s in range(3)]

    # 1 calibration, temperature fitted on the validation falls
    rows, sel = [], []
    for name, runs in SYS.items():
        for s, r in enumerate(runs):
            zt, zv = (np.load(D.runs / r / f"{p}_logits.npz", allow_pickle=True) for p in ("test", "val"))
            for lev in ("fine", "coarse"):
                T = ev.fit_temperature(zv[f"{lev}_logit_mean"], zv[f"true_{lev}"]); L, y = zt[f"{lev}_logit_mean"], zt[f"true_{lev}"]
                for lab, t in (("before", 1.0), ("after", T)):
                    c = ev.calibration(ev.softmax(L / t), y); rows.append({"model": name, "split": s + 1, "level": lev, "temperature": lab, "T": t, "accuracy": float((L.argmax(1) == y).mean()), **c})
                # selective classification per meteorite: mean calibrated probability of its images; threshold chosen on validation
                M = {}
                for part, z in (("val", zv), ("test", zt)):
                    m = pd.Series([D.M.meteorite_id[i] for i in z["image_id"]]); P = pd.DataFrame(ev.softmax(z[f"{lev}_logit_mean"] / T)).groupby(m.values).mean(); yy = pd.Series(z[f"true_{lev}"]).groupby(m.values).first()
                    M[part] = (P.values.max(1), P.values.argmax(1) == yy.values)
                cv, kv = M["val"]; ct, kt = M["test"]; cov, risk, acc, aurc = ev.risk_coverage(ct, kt); target = {"fine": .80, "coarse": .95}[lev]
                o = np.argsort(-cv); run = np.cumsum(kv[o]) / np.arange(1, len(o) + 1); ok = np.where((run >= target) & (np.arange(len(o)) >= 19))[0]
                th = cv[o][ok[-1]] if len(ok) else np.inf; keep = ct >= th
                sel.append({"model": name, "split": s + 1, "level": lev, "meteorites": len(ct), "accuracy_all": kt.mean(), "aurc": aurc, **{f"accuracy_top{int(q*100)}%": acc[int(round(q * len(ct))) - 1] for q in (.25, .5, .75)},
                            "target_on_validation": target, "coverage_at_target": keep.mean(), "accuracy_at_target": kt[keep].mean() if keep.any() else np.nan})
    C = pd.DataFrame(rows).round(7); C.to_csv(out / "calibration.csv", index=False); Q = pd.DataFrame(sel).round(7); Q.to_csv(out / "selective_classification.csv", index=False)
    print("CALIBRATION (mean of three splits)"); print(C.groupby(["model", "level", "temperature"])[["T", "accuracy", "mean_confidence", "ece", "brier", "nll"]].mean().round(3).to_string())
    print("\nSELECTIVE, per meteorite (mean of three splits)"); print(Q.groupby(["model", "level"])[[c for c in Q if c.startswith(("acc", "aurc", "cov"))]].mean().round(3).to_string())

    # 2 number of training falls per type
    rows = []
    for name, runs in {**SYS, "DenseNet121, fine": st.DENSE}.items():
        X = []
        for s, r in enumerate(runs):
            f = S[s][S[s].split == "train"].groupby("fine_label").group_id.nunique(); p = D.pred(r)[0]; X.append(p.assign(split=s, nf=p.true_fine.map(f).fillna(0)))
        X = pd.concat(X); X["bin"] = pd.cut(X.nf, [-1, 9, 29, 10_000], labels=["<10 falls", "10-29 falls", ">=30 falls"])
        for b, g in X.groupby("bin", observed=True):
            for lev in ("fine", "coarse"):
                v = ratio_ci((g[f"pred_{lev}"] == g[f"true_{lev}"]).values.astype(float), np.ones(len(g)), g.cluster.values)
                rows.append({"model": name, "training_falls": b, "level": lev, "images": len(g), "types": g.true_fine.nunique(), "accuracy": v[0], "low": v[1], "high": v[2]})
    F = pd.DataFrame(rows).round(7); F.to_csv(out / "accuracy_by_training_falls.csv", index=False); print("\nTRAINING FALLS (three splits pooled)"); print(F.to_string(index=False))

    # 3 light type: all images, and only meteorites with PPL, XPL and RL images (each meteorite counts once per light type)
    rows = []
    for name, runs in SYS.items():
        X = pd.concat([D.pred(r)[0].assign(split=s) for s, r in enumerate(runs)]); X["key"] = X.meteorite_id + "|" + X.split.astype(str)
        has = X.groupby("key").illumination.agg(set); full = set(has[has.map(lambda z: {"PPL", "XPL", "RL"} <= z)].index)
        for lev in ("fine", "coarse"):
            X["ok"] = (X[f"pred_{lev}"] == X[f"true_{lev}"]).astype(float)
            for l in ("PPL", "XPL", "RL"):
                g = X[X.illumination == l]; v = ratio_ci(g.ok.values, np.ones(len(g)), g.cluster.values); rows.append({"model": name, "level": lev, "set": "all images", "light": l, "n": len(g), "accuracy": v[0], "low": v[1], "high": v[2]})
            m = X[X.key.isin(full)].groupby(["key", "illumination"]).agg(ok=("ok", "mean"), cluster=("cluster", "first")).reset_index(); W = m.pivot(index="key", columns="illumination", values="ok"); cl = m.groupby("key").cluster.first().reindex(W.index)
            for l in ("PPL", "XPL", "RL"):
                v = ratio_ci(W[l].values, np.ones(len(W)), cl.values); rows.append({"model": name, "level": lev, "set": "same meteorites, all three lights", "light": l, "n": len(W), "accuracy": v[0], "low": v[1], "high": v[2]})
            for x, y in (("XPL", "PPL"), ("XPL", "RL"), ("PPL", "RL")):
                v = ratio_ci((W[x] - W[y]).values, np.ones(len(W)), cl.values); rows.append({"model": name, "level": lev, "set": "same meteorites, difference", "light": f"{x} - {y}", "n": len(W), "accuracy": v[0], "low": v[1], "high": v[2]})
    I = pd.DataFrame(rows).round(7); I.to_csv(out / "accuracy_by_light.csv", index=False); print("\nLIGHT (three splits pooled)"); print(I[I.model != "Swin, patches"].to_string(index=False))

    # 4 meteorite-disjoint: images of falls that are also in training versus new falls
    p = D.pred("S_metdisj_masked")[0]; tr = set(D.M[(D.M.meteorite_disjoint_seed0 == "train") & (D.M.subset == "min50")].fall_group_id); p["shared"] = p.cluster.isin(tr); rows = []
    for nm, g in (("all", p), ("fall also in training", p[p.shared]), ("new fall", p[~p.shared])):
        for lev in ("fine", "coarse"):
            v = ratio_ci((g[f"pred_{lev}"] == g[f"true_{lev}"]).values.astype(float), np.ones(len(g)), g.cluster.values); rows.append({"images_of": nm, "level": lev, "images": len(g), "falls": g.cluster.nunique(), "accuracy": v[0], "low": v[1], "high": v[2]})
    q = p[p.true_fine != "CO3.05 Chondrite"] if "CO3.05 Chondrite" in set(p.true_fine) else p[~p.true_fine.str.startswith("CO3.05")]
    for nm, g in (("fall also in training, without CO3.05", q[q.shared]), ("new fall, without CO3.05", q[~q.shared])):
        v = ratio_ci((g.pred_fine == g.true_fine).values.astype(float), np.ones(len(g)), g.cluster.values); rows.append({"images_of": nm, "level": "fine", "images": len(g), "falls": g.cluster.nunique(), "accuracy": v[0], "low": v[1], "high": v[2]})
    G = pd.DataFrame(rows).round(7); G.to_csv(out / "meteorite_disjoint_shared_falls.csv", index=False); print("\nMETEORITE-DISJOINT"); print(G.to_string(index=False))

    # 5 where the type errors go
    rows = []
    for name, runs in SYS.items():
        X = pd.concat([D.pred(r)[0] for r in runs]); e = X[X.pred_fine != X.true_fine]; same = (e.pred_fine.map(D.g) == e.true_coarse).mean(); rows.append({"model": name, "type_errors": len(e), "share_within_right_group": same})
        if name == "Swin, whole image":
            e.groupby(["true_fine", "pred_fine"]).size().sort_values(ascending=False).head(40).rename("images").to_csv(out / "most_common_type_errors.csv")
            pc = X.assign(ok=X.pred_fine == X.true_fine).groupby("true_fine").agg(images=("ok", "size"), falls=("cluster", "nunique"), recall=("ok", "mean")).sort_values("recall", ascending=False).round(3); pc.to_csv(out / "recall_by_type.csv"); print("\nRECALL BY TYPE, whole image"); print(pc.to_string())
    print("\n" + pd.DataFrame(rows).round(3).to_string(index=False)); pd.DataFrame(rows).round(7).to_csv(out / "type_errors_within_group.csv", index=False)


if __name__ == "__main__":
    main()
