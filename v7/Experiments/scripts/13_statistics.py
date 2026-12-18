#!/usr/bin/env python3
"""All scores with intervals, the planned comparisons, calibration, rare types, illumination and selective classification.
Needs no GPU; works on the saved predictions only.

Intervals: 95 %, 10,000 bootstrap resamples of whole falls (pairing groups).
Three-split averages: one resample of falls is applied to all three test sets at once, because the test sets of different
splits share falls; treating them as independent would make the intervals too narrow.
Paired comparisons: the same resamples for both systems, plus the exact McNemar test on one answer per meteorite
(mean image probability). Holm correction within each family of comparisons, separately for accuracy and macro-F1.
Macro-F1 is averaged over the true types of the test set.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v7eval as ev  # noqa: E402

warnings.filterwarnings("ignore")
B = 10_000
PATCH = ["S_E5_masked_B0", "S_E5_masked_B0_seed1", "S_E5_masked_B0_seed2"]
WHOLE = ["S_resizeA_masked_B0", "I_basetest_s1", "I_basetest_s2"]
FINAL = [f"I_final_s{s}" for s in range(3)]
DENSE = ["D_masked_B0_fine", "D_masked_B0_fine_seed1", "D_masked_B0_fine_seed2"]
# added 18 Dec 2026: two VLM tests without further training (phase 6)
ONLY32 = "V_masked_B0_only32_test"                       # answers limited to the 32 types, by likelihood
FEATB = [f"V_feat_base_probe/s{s}" for s in range(3)]    # classifier on the features of the original model, three splits
FEATT = ["V_feat_tuned_probe/s0"]                         # the same on the features of the fine-tuned model, split 1


class Data:
    def __init__(self, runs, root, v2):
        self.runs, self.v2 = runs, v2
        M = pd.read_csv(root / "Split_Manifest.csv", dtype=str, keep_default_na=False).set_index("image_id")
        self.M = M; self.g = dict(zip(M.fine_label, M.coarse_label)); self.cache = {}
        self.group_from_type = set()   # runs whose group per meteorite is the group of the meteorite's type answer

    def temperature_only32(self):
        """one temperature for the 32-type VLM scores, fitted on the validation images (as planned in vlm_label_scores.py)"""
        z = np.load(self.runs / "V_masked_B0_only32_val" / "val_label_scores.npz"); return ev.fit_temperature(z["logp"], z["true"])

    def pred(self, name):
        """one row per test image: true/pred fine and coarse, meteorite, fall, illumination"""
        if name in self.cache:
            return self.cache[name]
        d = self.runs / name; P = {}
        if name == "V2_orig":
            a = pd.read_csv(self.v2, dtype=str, keep_default_na=False)
            p = pd.DataFrame({"image_id": a.image_id, "true_fine": a.true_label, "pred_fine": a.pred_exact.replace("", "<none>")})
        elif name == ONLY32:
            a = pd.read_csv(d / "test_predictions.csv", dtype=str, keep_default_na=False)
            p = pd.DataFrame({"image_id": a.image_id, "true_fine": a.true_fine_label, "pred_fine": a.pred_fine_label})
            z = np.load(d / "test_label_scores.npz", allow_pickle=True); pos = {i: n for n, i in enumerate(z["image_id"])}; ix = [pos[i] for i in p.image_id]
            lab = list(z["labels"]); P["fine"] = (ev.softmax(z["logp"][ix] / self.temperature_only32()), lab)
            assert (np.array(lab)[P["fine"][0].argmax(1)] == p.pred_fine.values).all(); self.group_from_type.add(name)
        elif name.startswith("V_feat_"):
            r, s = name.split("/"); z = np.load(self.runs / r / f"test_probs_split{s[1:]}.npz", allow_pickle=True); lab = list(z["labels"])
            p = pd.DataFrame({"image_id": z["image_id"].astype(str), "true_fine": np.array(lab)[z["true"]], "pred_fine": np.array(lab)[z["prob"].argmax(1)]})
            P["fine"] = (z["prob"], lab); self.group_from_type.add(name)
        elif name.startswith("V"):
            a = pd.read_csv(d / "answers_scored.csv", dtype=str, keep_default_na=False)
            p = pd.DataFrame({"image_id": a.image_id, "true_fine": a.true_label, "pred_fine": a.pred_exact.replace("", "<none>")})
        else:
            a = pd.read_csv(d / "test_predictions.csv", dtype=str, keep_default_na=False)
            p = a.rename(columns={f"{x}_{l}_label": f"{x}_{l}" for x in ("true", "pred") for l in ("fine", "coarse")})
            f = d / "test_logits.npz"
            if f.exists():
                z = np.load(f, allow_pickle=True); pos = {i: n for n, i in enumerate(z["image_id"])}; ix = [pos[i] for i in p.image_id]
                if "logits" in z.files:
                    lev = "coarse" if len(z["labels"]) == 5 else "fine"; P[lev] = (ev.softmax(z["logits"][ix]), list(z["labels"]))
                else:
                    for lev in ("fine", "coarse"):
                        P[lev] = (ev.softmax(z[f"{lev}_logit_mean"][ix]), list(z[f"{lev}_labels"]))
        p["true_coarse"] = p.image_id.map(self.M.coarse_label)
        if "pred_coarse" not in p and "pred_fine" in p:
            p["pred_coarse"] = p.pred_fine.map(lambda x: self.g.get(x, "<none>")); p.attrs["coarse_from_fine"] = True
        if "pred_fine" not in p:
            p["pred_fine"] = ""; p["true_fine"] = p.image_id.map(self.M.fine_label)
        for k, c in (("meteorite_id", "meteorite_id"), ("cluster", "fall_group_id"), ("illumination", "illumination"), ("subset", "subset")):
            p[k] = p.image_id.map(self.M[c])
        if name.startswith("V"):                     # the VLM test sets have all types; compare on the 32 types like Swin
            keep = p.subset == "min50"; p = p[keep].reset_index(drop=True)
        assert p.notna().all().all(), name
        self.cache[name] = (p, P)
        return self.cache[name]

    def meteorite(self, name, lev):
        """one answer per meteorite: mean image probability (VLM: majority answer, first in alphabet on ties)"""
        p, P = self.pred(name); t = p.groupby("meteorite_id")[[f"true_{lev}", "cluster"]].first()
        if lev == "coarse" and name in self.group_from_type:
            t["pred"] = self.meteorite(name, "fine").pred.map(self.g)
        elif lev in P and not (name.startswith("D_") and lev == "coarse"):
            Q, lab = P[lev]; q = pd.DataFrame(Q).groupby(p.meteorite_id.values).mean().reindex(t.index); t["pred"] = np.array(lab)[q.values.argmax(1)]
        else:
            t["pred"] = p.groupby("meteorite_id")[f"pred_{lev}"].agg(lambda s: s.value_counts().sort_index(kind="stable").pipe(lambda v: v[v == v.max()].index[0]))
        return t


def counts(t, p, falls, ix, labels):
    """per-fall counts needed for accuracy and macro-F1"""
    n = len(ix); c = np.array([ix[f] for f in falls]); li = {l: i for i, l in enumerate(labels)}; K = len(labels)
    ti = np.array([li[x] for x in t]); pi = np.array([li.get(x, K) for x in p])
    A, T, Q = np.zeros((n, K)), np.zeros((n, K)), np.zeros((n, K + 1))
    np.add.at(A, (c, ti), ti == pi); np.add.at(T, (c, ti), 1); np.add.at(Q, (c, pi), 1)
    return A, T, Q[:, :K]


def scores(A, T, Q):
    f1 = np.where(T > 0, 2 * A / np.maximum(T + Q, 1e-12), np.nan)
    return {"accuracy": A.sum(-1) / np.maximum(T.sum(-1), 1e-12), "macro_f1": np.nanmean(f1, axis=-1)}


def dist(D, names, lev, unit="image"):
    """point estimate and bootstrap distribution, averaged over the given runs (one per split), same fall resamples in all"""
    parts = []
    for n in names:
        if unit == "image":
            p, _ = D.pred(n); parts.append((p[f"true_{lev}"], p[f"pred_{lev}"], p.cluster))
        else:
            m = D.meteorite(n, lev); parts.append((m[f"true_{lev}"], m.pred, m.cluster))
    falls = sorted(set().union(*[set(x[2]) for x in parts])); ix = {f: i for i, f in enumerate(falls)}; n = len(falls)
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B).astype(float)
    pt, ds = [], []
    for t, p, c in parts:
        labels = sorted(set(t)); A, T, Q = counts(t, p, c, ix, labels)
        pt.append(scores(A.sum(0), T.sum(0), Q.sum(0))); ds.append(scores(W @ A, W @ T, W @ Q))
    return {k: (float(np.mean([x[k] for x in pt])), np.mean([x[k] for x in ds], axis=0), [x[k] for x in pt]) for k in ("accuracy", "macro_f1")}


def main():
    ap = argparse.ArgumentParser()
    for x in ("--runs", "--root", "--v2", "--out"):
        ap.add_argument(x, required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); D = Data(Path(a.runs), Path(a.root), Path(a.v2))

    # ---------------------------------------------------------------- 1. every run, every level
    desc = {  # run: (model, split, training images, test images)
        **{PATCH[s]: ("Swin, patches", f"fall-disjoint {s+1}", "labels hidden", "labels hidden") for s in range(3)},
        **{WHOLE[s]: ("Swin, whole image", f"fall-disjoint {s+1}", "labels hidden", "labels hidden") for s in range(3)},
        **{FINAL[s]: ("Swin, whole image, balanced", f"fall-disjoint {s+1}", "labels hidden", "labels hidden") for s in range(3)},
        **{DENSE[s]: ("DenseNet121, fine", f"fall-disjoint {s+1}", "labels hidden", "labels hidden") for s in range(3)},
        "D_masked_B0_coarse": ("DenseNet121, group", "fall-disjoint 1", "labels hidden", "labels hidden"), "D_orig_B0_fine": ("DenseNet121, fine", "fall-disjoint 1", "original", "original"),
        "V_masked_B0_test": ("VLM", "fall-disjoint 1", "labels hidden", "labels hidden"),
        "S_E2_orig_B0": ("Swin, patches", "fall-disjoint 1", "original", "original"), "S_E2_testq95": ("Swin, patches", "fall-disjoint 1", "original", "re-saved only"),
        "S_E2_testmask": ("Swin, patches", "fall-disjoint 1", "original", "labels hidden"), "S_E5_testorig": ("Swin, patches", "fall-disjoint 1", "labels hidden", "original"),
        "S_E3_maskid_B0": ("Swin, patches", "fall-disjoint 1", "number hidden", "number hidden"), "S_E4_maskscale_B0": ("Swin, patches", "fall-disjoint 1", "scale bar hidden", "scale bar hidden"),
        "S_E8_random_B0": ("Swin, patches", "fall-disjoint 1", "random areas hidden", "random areas hidden"), "S_E7_annot_B0": ("Swin, patches", "fall-disjoint 1", "labels only", "labels only"),
        "S_E9_gray_B0": ("Swin, patches", "fall-disjoint 1", "labels hidden, grey", "labels hidden, grey"), "S_E10_cnorm_B0": ("Swin, patches", "fall-disjoint 1", "labels hidden, colour-normalised", "labels hidden, colour-normalised"),
        "S_flat_masked_B0": ("Swin, patches, fine head only", "fall-disjoint 1", "labels hidden", "labels hidden"), "S_coarse_masked_B0": ("Swin, patches, group head only", "fall-disjoint 1", "labels hidden", "labels hidden"),
        "S_hier02_masked_B0": ("Swin, patches, hierarchy loss 0.2", "fall-disjoint 1", "labels hidden", "labels hidden"), "S_hier05_masked_B0": ("Swin, patches, hierarchy loss 0.5", "fall-disjoint 1", "labels hidden", "labels hidden"),
        "S_patchD_masked_B0": ("Swin, trained on patches, tested on whole images", "fall-disjoint 1", "labels hidden", "labels hidden"),
        "S_metdisj_masked": ("Swin, patches", "meteorite-disjoint", "labels hidden", "labels hidden"),
        "S_E1_orig_A": ("Swin, patches", "image-level (v6)", "original", "original"), "S_E1_testmask": ("Swin, patches", "image-level (v6)", "original", "labels hidden"),
        "S_E6_annot_A": ("Swin, patches", "image-level (v6)", "labels only", "labels only"),
        "A_C_swin_e09_test": ("Swin, patches, December 9 epochs", "image-level (v6)", "original", "original"), "A_C_swin_e30_test": ("Swin, patches, December 30 epochs", "image-level (v6)", "original", "original"),
        "V2_orig": ("VLM, December", "image-level (v6)", "original", "original"), "VA_testq95_test": ("VLM, December", "image-level (v6)", "original", "re-saved only"), "VA_testmask_test": ("VLM, December", "image-level (v6)", "original", "labels hidden"),
        "VA_testid_test": ("VLM, December", "image-level (v6)", "original", "number hidden"), "VA_testrandom_test": ("VLM, December", "image-level (v6)", "original", "random areas hidden"),
        "VA_testannot_test": ("VLM, December", "image-level (v6)", "original", "labels only"),
        "V_orig_B0_test": ("VLM", "fall-disjoint 1", "original", "original"), ONLY32: ("VLM, answer limited to the 32 types", "fall-disjoint 1", "labels hidden", "labels hidden"),
        **{FEATB[s]: ("VLM features, original model, classifier", f"fall-disjoint {s+1}", "labels hidden", "labels hidden") for s in range(3)},
        FEATT[0]: ("VLM features, fine-tuned model, classifier", "fall-disjoint 1", "labels hidden", "labels hidden")}
    rows = []
    for name, (model, sp, tr, te) in desc.items():
        p, P = D.pred(name)
        for lev in ("fine", "coarse"):
            if (lev == "fine" and name in ("S_coarse_masked_B0", "D_masked_B0_coarse")) or (lev == "coarse" and name == "S_flat_masked_B0"):
                continue
            for unit in ("image", "meteorite"):
                d = dist(D, [name], lev, unit); t = p if unit == "image" else D.meteorite(name, lev).rename(columns={"pred": f"pred_{lev}"})
                lab = sorted(set(t[f"true_{lev}"])); m = ev.metric_point(t[f"true_{lev}"], t[f"pred_{lev}"], lab)
                r = {"run": name, "model": model, "split": sp, "training_images": tr, "test_images": te, "level": {"fine": "type", "coarse": "group"}[lev], "unit": unit, "n": len(t), "falls": t.cluster.nunique()}
                assert abs(m["accuracy"] - d["accuracy"][0]) < 1e-9 and abs(m["macro_f1"] - d["macro_f1"][0]) < 1e-9, name
                for k in ("accuracy", "macro_f1"):
                    r[k] = d[k][0]; r[f"{k}_low"], r[f"{k}_high"] = ev.ci(d[k][1])
                r.update({k: m[k] for k in ("balanced_accuracy", "macro_precision", "macro_recall", "weighted_f1")})
                if unit == "image" and lev in P:
                    Q, l = P[lev]; r["top3_accuracy"] = ev.topk_accuracy(Q, [l.index(x) for x in p[f"true_{lev}"]], 3) if lev == "fine" else np.nan
                rows.append(r)
    E = pd.DataFrame(rows).round(7); E.to_csv(out / "Experiment_Results.csv", index=False)

    # ---------------------------------------------------------------- 2. three-split averages
    rows = []
    for label, runs in (("Swin, patches", PATCH), ("Swin, whole image", WHOLE), ("Swin, whole image, balanced", FINAL), ("DenseNet121, fine", DENSE), ("VLM features, original model", FEATB)):
        for lev in ("fine", "coarse"):
            for unit in ("image", "meteorite"):
                d = dist(D, runs, lev, unit); r = {"model": label, "level": {"fine": "type", "coarse": "group"}[lev], "unit": unit}
                for k in d:
                    lo, hi = ev.ci(d[k][1]); r.update({k: d[k][0], f"{k}_low": lo, f"{k}_high": hi, f"{k}_sd_over_splits": np.std(d[k][2], ddof=1), f"{k}_per_split": " / ".join(f"{x:.3f}" for x in d[k][2])})
                rows.append(r)
    S3 = pd.DataFrame(rows).round(7); S3.to_csv(out / "Three_Split_Averages.csv", index=False)
    print(S3[["model", "level", "unit", "accuracy", "accuracy_low", "accuracy_high", "macro_f1", "macro_f1_low", "macro_f1_high", "accuracy_per_split"]].to_string(index=False))

    # ---------------------------------------------------------------- 3. planned paired comparisons
    H, O = "labels hidden", "original"
    fams = {
        "A models (three splits)": [("Swin patches - DenseNet", PATCH, DENSE, ("fine",)), ("Swin whole image - Swin patches", WHOLE, PATCH, ("fine", "coarse")),
                                    ("Swin balanced - Swin whole image", FINAL, WHOLE, ("fine", "coarse"))],
        "B VLM (split 1)": [("VLM - Swin patches", ["V_masked_B0_test"], PATCH[:1], ("fine", "coarse")), ("VLM - Swin whole image", ["V_masked_B0_test"], WHOLE[:1], ("fine", "coarse"))],
        "C labels, new falls (split 1)": [("all labels hidden - original", PATCH[:1], ["S_E2_orig_B0"], ("fine", "coarse")), ("number hidden - original", ["S_E3_maskid_B0"], ["S_E2_orig_B0"], ("fine", "coarse")),
                                          ("scale bar hidden - original", ["S_E4_maskscale_B0"], ["S_E2_orig_B0"], ("fine", "coarse")), ("all labels hidden - random areas hidden", PATCH[:1], ["S_E8_random_B0"], ("fine", "coarse")),
                                          ("labels only - labels hidden", ["S_E7_annot_B0"], PATCH[:1], ("fine", "coarse")), ("DenseNet: labels hidden - original", DENSE[:1], ["D_orig_B0_fine"], ("fine",)),
                                          ("Swin trained on original: tested with labels hidden - re-saved only", ["S_E2_testmask"], ["S_E2_testq95"], ("fine", "coarse"))],
        "D labels, v6 split": [("Swin: labels hidden at test - original", ["S_E1_testmask"], ["S_E1_orig_A"], ("fine", "coarse")), ("VLM: labels hidden at test - original", ["VA_testmask_test"], ["V2_orig"], ("fine", "coarse")),
                               ("VLM: re-saved only - original", ["VA_testq95_test"], ["V2_orig"], ("fine", "coarse")),
                               ("VLM: number hidden at test - original", ["VA_testid_test"], ["V2_orig"], ("fine", "coarse")),
                               ("VLM: random areas hidden at test - original", ["VA_testrandom_test"], ["V2_orig"], ("fine", "coarse")),
                               ("VLM: labels hidden at test - random areas hidden at test", ["VA_testmask_test"], ["VA_testrandom_test"], ("fine", "coarse"))],
        "E design choices (split 1)": [("fine head only - both heads", ["S_flat_masked_B0"], PATCH[:1], ("fine",)), ("group head only - both heads", ["S_coarse_masked_B0"], PATCH[:1], ("coarse",)),
                                       ("hierarchy loss 0.2 - none", ["S_hier02_masked_B0"], PATCH[:1], ("fine", "coarse")), ("hierarchy loss 0.5 - none", ["S_hier05_masked_B0"], PATCH[:1], ("fine", "coarse")),
                                       ("grey - colour", ["S_E9_gray_B0"], PATCH[:1], ("fine", "coarse")), ("colour-normalised - colour", ["S_E10_cnorm_B0"], PATCH[:1], ("fine", "coarse")),
                                       ("patch-trained on whole images - patches", ["S_patchD_masked_B0"], PATCH[:1], ("fine", "coarse"))],
        # added 18 Dec 2026 (phase 6); new families, so the P values of A-G are unchanged
        "H VLM, labels visible (split 1)": [("VLM: original - labels hidden", ["V_orig_B0_test"], ["V_masked_B0_test"], ("fine", "coarse"))],
        "I VLM without further training": [("VLM limited to 32 types - VLM free answer", [ONLY32], ["V_masked_B0_test"], ("fine", "coarse")),
                                           ("VLM limited to 32 types - Swin whole image", [ONLY32], WHOLE[:1], ("fine", "coarse")),
                                           ("VLM features, original model - Swin whole image", FEATB, WHOLE, ("fine", "coarse")),
                                           ("VLM features, fine-tuned model - VLM free answer", FEATT, ["V_masked_B0_test"], ("fine", "coarse"))]}
    rows = []
    for fam, items in fams.items():
        for txt, x, y, levs in items:
            for lev in levs:
                for unit in ("image", "meteorite"):
                    for n1, n2 in zip(x, y):
                        assert set(D.pred(n1)[0].image_id) == set(D.pred(n2)[0].image_id), (n1, n2)
                    dx, dy = dist(D, x, lev, unit), dist(D, y, lev, unit)
                    mc = [ev.mcnemar_exact(*(lambda p, q: ((p.pred == p[f"true_{lev}"]).values, (q.pred == q[f"true_{lev}"]).reindex(p.index).values))(D.meteorite(i, lev), D.meteorite(j, lev))) for i, j in zip(x, y)] if unit == "meteorite" else []
                    for k in ("accuracy", "macro_f1"):
                        d = dx[k][1] - dy[k][1]; lo, hi = ev.ci(d)
                        r = {"family": fam, "comparison": txt, "level": {"fine": "type", "coarse": "group"}[lev], "unit": unit, "metric": k, "first": dx[k][0], "second": dy[k][0], "difference": dx[k][0] - dy[k][0], "low": lo, "high": hi,
                             "p_bootstrap": float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 2 / B)), "splits": len(x), "difference_per_split": " / ".join(f"{i-j:+.3f}" for i, j in zip(dx[k][2], dy[k][2]))}
                        if k == "accuracy":
                            r["cohens_h"] = ev.cohens_h(dx[k][0], dy[k][0])
                            if mc:
                                r["mcnemar_first_only / second_only / p, per split"] = "; ".join(f"{m['a_only_correct']}/{m['b_only_correct']}/{m['p_mcnemar_exact']:.3g}" for m in mc)
                        rows.append(r)
    C = pd.DataFrame(rows); C["p_holm"] = np.nan
    for _, ix in C.groupby(["family", "unit", "metric"]).groups.items():
        C.loc[ix, "p_holm"] = ev.holm(C.loc[ix, "p_bootstrap"])
    C.round(7).to_csv(out / "Statistical_Analysis.csv", index=False)
    for fam, g in C[C.unit == "image"].groupby("family"):
        print("\n" + fam); print(g[["comparison", "level", "metric", "first", "second", "difference", "low", "high", "p_holm", "difference_per_split"]].round(3).to_string(index=False))
    print("\nper meteorite, accuracy"); print(C[(C.unit == "meteorite") & (C.metric == "accuracy")][["comparison", "level", "first", "second", "difference", "low", "high", "p_holm", "mcnemar_first_only / second_only / p, per split"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
