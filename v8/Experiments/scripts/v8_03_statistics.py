#!/usr/bin/env python3
"""v8 statistics (V8_Protocol.md, "Comparisons"), CPU only, on the saved test probabilities of split 1.

1. Every v8 system and the two v7 reference systems: type and group, accuracy and macro-F1, per image and per meteorite,
   with 95 % intervals from 10,000 bootstrap resamples of falls (the machinery of scripts/13_statistics.py, unchanged).
2. Family J: each technique's chosen system against the v7 VLM with 32-type answers and against the whole-image Swin model;
   paired bootstrap of falls, exact McNemar test per meteorite, Holm correction within the family (per unit and metric, as in v7).
   For T2 the chosen system is the probe fused with Swin at the weight chosen on validation (w = 0 is the probe alone).
3. Look-alike pairs (exploratory, not part of the protocol's tests): on test images of types that have a look-alike partner
   (lookalike_pairs.csv, from Swin's validation confusions), how often each system names the partner, and T4a - T3.

As in v7, the group of a VLM-based system is the group of its type answer; the Swin reference uses its own group head, and its
answer per meteorite averages its probabilities without a temperature (T1 applied one, so T1's table differs slightly per meteorite).

    python3 scripts/v8_03_statistics.py --v8runs results_20261218_2322/runs --t1 results_local/T1_fusion \
        --v7runs ../../Revision_v7/Experiments/results_20261218/runs --root ../../Revision_v7 --out analysis_v8
    (in the GitHub repository: results_20261220_0531/runs, which holds the same files, and ../../v7 instead of ../../Revision_v7)
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location("st13", HERE / "13_statistics.py"); st = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(st)
ev, B = st.ev, st.B
REF_VLM, REF_SWIN = st.ONLY32, st.WHOLE[0]
REFS = {REF_VLM: "VLM of v7, 32-type answers (reference)", REF_SWIN: "Swin, whole image (reference)"}
# technique: (label, probabilities file relative to --v8runs, or to --t1 when it starts with '@', row of the saved test_scores.csv)
TECH = {
    "T1": ("T1: v7 VLM 32-type answers + Swin", "@test_probs.npz", ("@test_scores.csv", "system", "T1 chosen")),
    "T2_base": ("T2: probe on original-model features + Swin", "T2_probe_base/test_probs_fused_split0.npz", ("T2_probe_base/test_scores.csv", "system", "probe + Swin")),
    "T2_v7tuned": ("T2: probe on v7 fine-tuned features + Swin", "T2_probe_v7tuned/test_probs_fused_split0.npz", ("T2_probe_v7tuned/test_scores.csv", "system", "probe + Swin")),
    "T2_T3": ("T2: probe on T3 features + Swin", "T2_probe_T3/test_probs_fused_split0.npz", ("T2_probe_T3/test_scores.csv", "system", "probe + Swin")),
    "T2_T5": ("T2: probe on T5 features + Swin", "T2_probe_T5/test_probs_fused_split0.npz", ("T2_probe_T5/test_scores.csv", "system", "probe + Swin")),
    "T3": ("T3: balanced fine-tuning, 3 epochs", "T3_final/test_probs.npz", ("T3_final/test_scores.csv", None, None)),
    "T4a": ("T4a: T3 + look-alike pair questions", "T4a_final/test_probs.npz", ("T4a_final/test_scores.csv", None, None)),
    "T5": ("T5: reinforcement fine-tuning from the v7 VLM", "T5_final/test_probs.npz", ("T5_final/test_scores.csv", None, None)),
}
# descriptive only (not chosen systems): the probes without Swin
EXTRA = {f"{k}_probe_only": (TECH[k][0].replace(" + Swin", " (probe alone)"), TECH[k][1].replace("_fused", ""), (TECH[k][2][0], "system", "probe"))
         for k in ("T2_base", "T2_v7tuned", "T2_T3", "T2_T5")}
LEV = {"fine": "type", "coarse": "group"}


class Data8(st.Data):
    def __init__(self, v7runs, root, files):
        super().__init__(v7runs, root, Path("/nonexistent")); self.files = files

    def pred(self, name):
        if name not in self.files:
            return super().pred(name)
        if name in self.cache:
            return self.cache[name]
        z = np.load(self.files[name], allow_pickle=True); lab = list(z["labels"])
        p = pd.DataFrame({"image_id": z["image_id"].astype(str), "true_fine": np.array(lab)[z["true"]], "pred_fine": np.array(lab)[z["prob"].argmax(1)]})
        assert (p.true_fine.values == p.image_id.map(self.M.fine_label).values).all(), name
        p["true_coarse"] = p.image_id.map(self.M.coarse_label); p["pred_coarse"] = p.pred_fine.map(lambda x: self.g.get(x, "<none>"))
        for k, c in (("meteorite_id", "meteorite_id"), ("cluster", "fall_group_id"), ("illumination", "illumination"), ("subset", "subset")):
            p[k] = p.image_id.map(self.M[c])
        assert p.notna().all().all(), name
        self.group_from_type.add(name); self.cache[name] = (p, {"fine": (z["prob"], lab)})
        return self.cache[name]


def saved_scores(path, col, val):
    t = pd.read_csv(path)
    if col:
        t = t[t[col] == val]
        if "split" in t:
            t = t[t.split == 0]
    assert len(t) == 1, path
    return t.iloc[0]


def describe(D, names, labels, expected):
    rows = []
    for n in names:
        for lev in ("fine", "coarse"):
            for unit in ("image", "meteorite"):
                d = st.dist(D, [n], lev, unit); r = {"system": n, "label": labels[n], "level": LEV[lev], "unit": unit}
                for k in ("accuracy", "macro_f1"):
                    r[k] = d[k][0]; r[f"{k}_low"], r[f"{k}_high"] = ev.ci(d[k][1])
                if n in expected:                    # the point estimates must equal the scores written on Colab
                    s = expected[n]
                    for k, col in (("accuracy", f"{LEV[lev]}_accuracy_{unit}"), ("macro_f1", f"{LEV[lev]}_f1_{unit}")):
                        if col in s.index and not (n == REF_SWIN and (lev == "coarse" or unit == "meteorite")):
                            assert abs(r[k] - float(s[col])) < 2e-5, (n, lev, unit, k, r[k], s[col])
                rows.append(r)
    return pd.DataFrame(rows)


def family_j(D, tech):
    rows = []
    for x in tech:
        for ref in (REF_VLM, REF_SWIN):
            assert set(D.pred(x)[0].image_id) == set(D.pred(ref)[0].image_id), (x, ref)
            for lev in ("fine", "coarse"):
                for unit in ("image", "meteorite"):
                    dx, dy = st.dist(D, [x], lev, unit), st.dist(D, [ref], lev, unit)
                    mc = None
                    if unit == "meteorite":
                        p, q = D.meteorite(x, lev), D.meteorite(ref, lev)
                        mc = ev.mcnemar_exact((p.pred == p[f"true_{lev}"]).values, (q.pred == q[f"true_{lev}"]).reindex(p.index).values)
                    for k in ("accuracy", "macro_f1"):
                        d = dx[k][1] - dy[k][1]; lo, hi = ev.ci(d)
                        r = {"family": "J v8 techniques (split 1)", "technique": x, "reference": REFS[ref], "level": LEV[lev], "unit": unit, "metric": k,
                             "technique_value": dx[k][0], "reference_value": dy[k][0], "difference": dx[k][0] - dy[k][0], "low": lo, "high": hi,
                             "p_bootstrap": float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 2 / B))}
                        if k == "accuracy":
                            r["cohens_h"] = ev.cohens_h(dx[k][0], dy[k][0])
                            if mc:
                                r["mcnemar_technique_only"], r["mcnemar_reference_only"], r["p_mcnemar"] = mc["a_only_correct"], mc["b_only_correct"], mc["p_mcnemar_exact"]
                        rows.append(r)
    C = pd.DataFrame(rows); C["p_holm"] = np.nan
    for _, ix in C.groupby(["family", "unit", "metric"]).groups.items():
        C.loc[ix, "p_holm"] = ev.holm(C.loc[ix, "p_bootstrap"])
    C["comparisons_in_holm_group"] = C.groupby(["family", "unit", "metric"]).p_bootstrap.transform("size")
    return C


def lookalike(D, names, labels, pairs_csv):
    """per system: on test images whose type has a look-alike partner, the share answered with the trained partner, with any listed
    partner (>= 5 Swin validation confusions), and the share answered correctly; T4a - T3 with a paired bootstrap of falls"""
    t = pd.read_csv(pairs_csv, dtype=str, keep_default_na=False)
    top = dict(zip(t.type, t.partner)); anyp = {r.type: {x.rsplit(" (", 1)[0] for x in r.all_partners.split("; ")} for r in t.itertuples()}
    base, _ = D.pred(names[0]); m = base[base.true_fine.isin(top)]; falls = sorted(m.cluster.unique()); fi = {f: i for i, f in enumerate(falls)}; n = len(falls)
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B).astype(float)
    per, rows, pair_rows = {}, [], []
    for s in names:
        p, _ = D.pred(s); p = p[p.true_fine.isin(top)].set_index("image_id").loc[m.image_id]
        hits = {"trained_partner": (p.pred_fine == p.true_fine.map(top)).to_numpy(float),
                "any_listed_partner": np.array([a in anyp[b] for a, b in zip(p.pred_fine, p.true_fine)], float),
                "correct": (p.pred_fine == p.true_fine).to_numpy(float)}
        c = np.array([fi[f] for f in p.cluster]); N = np.bincount(c, minlength=n).astype(float)
        per[s] = {k: (v.mean(), (W @ np.bincount(c, weights=v, minlength=n)) / (W @ N)) for k, v in hits.items()}
        r = {"system": s, "label": labels[s], "images": len(p), "falls": n}
        for k, (pt, ds) in per[s].items():
            r[k] = pt; r[f"{k}_low"], r[f"{k}_high"] = ev.ci(ds)
        rows.append(r)
        g = p.assign(tp=hits["trained_partner"], ok=hits["correct"]).groupby("true_fine")
        for ty, gg in g:
            pair_rows.append({"type": ty, "trained_partner": top[ty], "system": s, "test_images": len(gg), "named_partner": int(gg.tp.sum()), "correct": int(gg.ok.sum())})
    R = pd.DataFrame(rows)
    diff = []
    for k in ("trained_partner", "any_listed_partner", "correct"):
        d = per["T4a"][k][1] - per["T3"][k][1]; lo, hi = ev.ci(d)
        diff.append({"comparison": "T4a - T3", "measure": k, "T4a": per["T4a"][k][0], "T3": per["T3"][k][0], "difference": per["T4a"][k][0] - per["T3"][k][0],
                     "low": lo, "high": hi, "p_bootstrap": float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 2 / B))})
    P = pd.DataFrame(pair_rows).pivot_table(index=["type", "trained_partner", "test_images"], columns="system", values=["named_partner", "correct"]).astype(int)
    P.columns = [f"{a}_{b}" for a, b in P.columns]
    return R, pd.DataFrame(diff), P.reset_index()


def main():
    ap = argparse.ArgumentParser()
    for x in ("--v8runs", "--t1", "--v7runs", "--root", "--out"):
        ap.add_argument(x, required=True)
    ap.add_argument("--pairs", default=str(HERE.parent / "lookalike_pairs.csv"))
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    v8, t1 = Path(a.v8runs), Path(a.t1)
    loc = lambda f: t1 / f[1:] if f.startswith("@") else v8 / f
    allsys = {**TECH, **EXTRA}
    D = Data8(Path(a.v7runs), Path(a.root), {k: loc(v[1]) for k, v in allsys.items()})
    labels = {**REFS, **{k: v[0] for k, v in allsys.items()}}
    expected = {k: saved_scores(loc(v[2][0]), v[2][1], v[2][2]) for k, v in allsys.items()}
    t1s = pd.read_csv(t1 / "test_scores.csv")              # T1 also saved the two references, scored the v8 way
    expected[REF_VLM] = t1s[t1s.system == "VLM, 32 types (v7)"].iloc[0]; expected[REF_SWIN] = t1s[t1s.system == "Swin, whole image (v7)"].iloc[0]

    E = describe(D, [REF_VLM, REF_SWIN, *TECH, *EXTRA], labels, expected)
    E.round(7).to_csv(out / "v8_Experiment_Results.csv", index=False)
    print("all point estimates equal the saved scores (Swin: per image only; v7 used its group head and untempered probabilities per meteorite)")
    show = E[E.level == "type"].pivot_table(index="system", columns="unit", values=["accuracy", "macro_f1"]).reindex([REF_VLM, REF_SWIN, *TECH, *EXTRA])
    print(show.round(3).to_string())

    C = family_j(D, list(TECH)); C.round(7).to_csv(out / "v8_Statistical_Analysis.csv", index=False)
    cols = ["technique", "reference", "level", "unit", "metric", "technique_value", "reference_value", "difference", "low", "high", "p_holm"]
    print("\nfamily J, type"); print(C[C.level == "type"][cols].round(3).to_string(index=False))

    R, Dd, P = lookalike(D, [REF_VLM, REF_SWIN, *TECH], labels, a.pairs)
    R.round(7).to_csv(out / "v8_Lookalike_Systems.csv", index=False); Dd.round(7).to_csv(out / "v8_Lookalike_T4a_vs_T3.csv", index=False); P.to_csv(out / "v8_Lookalike_Per_Type.csv", index=False)
    print("\nlook-alike types:"); print(R[["system", "images", "trained_partner", "any_listed_partner", "correct"]].round(3).to_string(index=False)); print(Dd.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
