#!/usr/bin/env python3
"""Improvement step 1: one answer per meteorite from all its images, and from several models. Needs no GPU.

Works on saved predictions only (val_logits.npz / test_logits.npz of Swin and DenseNet, answers_scored.csv of the VLM).
  1. Choose, on the VALIDATION falls only:
       - for every single model, how to combine the images of a meteorite;
       - for the combination of models, the model weights (steps of 0.25, summing to 1) and how to combine the images.
     Criterion: macro-F1 per meteorite; ties: accuracy, then the simpler option (fewer models, earlier method).
     The choice is written to choice.json.
  2. With --test: read choice.json (never choose again) and score the test falls once. Without choice.json it refuses.

Ways to combine the images of one meteorite:
  mean_prob    mean of the class probabilities
  mean_logp    mean of the log probabilities (an image that rules a type out counts strongly)
  light_mean   mean per light type first (PPL, XPL, RL), then over the light types
  conf_weight  mean weighted by each image's highest probability
  majority     most frequent image-level answer (ties: higher mean probability)

Every system is reported three ways, so that using more images is not mistaken for a better model:
  image        every image counts once (as in the earlier tables)
  one_view     every meteorite counts once, judged from ONE of its images (the average over its images)
  all_views    every meteorite counts once, judged from ALL its images
Intervals: 95 %, 10,000 bootstrap resamples of whole falls.

    python3 10_combine_views.py --runs runs --splits splits --seed 0 --out combine_seed0
    python3 10_combine_views.py --runs runs --splits splits --seed 0 --out combine_seed0 --test
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v7eval as ev  # noqa: E402

METHODS = ["mean_prob", "mean_logp", "light_mean", "conf_weight", "majority"]
EPS = 1e-3


def run_names(seed):
    if seed == 0:
        return {"swin_patch": "S_E5_masked_B0", "swin_whole": "S_resizeA_masked_B0", "densenet": ("D_masked_B0_fine", "D_masked_B0_coarse"),
                "vlm": "V_masked_B0"}
    return {"swin_patch": f"S_E5_masked_B0_seed{seed}", "swin_whole": f"I_basetest_s{seed}", "densenet": (f"D_masked_B0_fine_seed{seed}", None)}


def align(ids, P, want):
    pos = {i: k for k, i in enumerate(ids)}
    missing = [i for i in want if i not in pos]
    if missing:
        raise SystemExit(f"{len(missing)} images have no prediction, e.g. {missing[:3]}")
    return np.asarray(P, float)[[pos[i] for i in want]]


def reorder(P, have, want):
    if set(have) != set(want):
        raise SystemExit(f"label lists differ: {sorted(set(have) ^ set(want))[:5]}")
    return P[:, [list(have).index(w) for w in want]]


def load_models(runs, names, part, img, fine, coarse, group_of):
    """{model: {'fine': n x 32, 'coarse': n x 5}} for the images of one split part."""
    out, ids = {}, list(img.image_id)
    M = np.array([[float(group_of[f] == c) for c in coarse] for f in fine])
    for name, r in names.items():
        if name.startswith("swin"):
            p = runs / r / f"{part}_logits.npz"
            if not p.exists():
                print(f"  {name}: {p} not found, left out"); continue
            z = np.load(p, allow_pickle=True)
            out[name] = {"fine": align(z["image_id"], reorder(z["fine_prob_mean"], z["fine_labels"], fine), ids),
                         "coarse": align(z["image_id"], reorder(z["coarse_prob_mean"], z["coarse_labels"], coarse), ids)}
        elif name == "densenet":
            p = runs / r[0] / f"{part}_logits.npz"
            if not p.exists():
                print(f"  {name}: {p} not found, left out"); continue
            z = np.load(p, allow_pickle=True)
            pf = align(z["image_id"], reorder(z["probs"], z["labels"], fine), ids)
            pc = pf @ M                                        # no coarse model for this split: sum the fine probabilities
            if r[1] and (runs / r[1] / f"{part}_logits.npz").exists():
                z = np.load(runs / r[1] / f"{part}_logits.npz", allow_pickle=True)
                pc = align(z["image_id"], reorder(z["probs"], z["labels"], coarse), ids)
            out[name] = {"fine": pf, "coarse": pc}
        else:
            p = runs / f"{r}_{part}" / "answers_scored.csv"
            if not p.exists():
                print(f"  {name}: {p} not found, left out"); continue
            a = pd.read_csv(p, dtype=str, keep_default_na=False).set_index("image_id").pred_exact
            ans = [a[i] for i in ids]                          # the VLM gives an answer, not probabilities
            pf = np.array([[float(x == f) for f in fine] if x in fine else [1 / len(fine)] * len(fine) for x in ans])
            pc = np.array([[float(group_of.get(x) == c) for c in coarse] if group_of.get(x) in coarse else [1 / len(coarse)] * len(coarse) for x in ans])
            out[name] = {"fine": pf, "coarse": pc, "answer": ans}
    return out


def combine_images(P, met, light, n_met, method):
    """P: n x K image probabilities; met: meteorite index per image. Returns n_met x K scores."""
    K = P.shape[1]

    def mean_by(idx, V, size, w=None):
        w = np.ones(len(idx)) if w is None else w
        S = np.zeros((size, K)); np.add.at(S, idx, V * w[:, None])
        return S / np.maximum(np.bincount(idx, weights=w, minlength=size), 1e-12)[:, None]

    if method == "mean_prob":
        return mean_by(met, P, n_met)
    if method == "mean_logp":
        return ev.softmax(mean_by(met, np.log((P + EPS) / (1 + EPS * K)), n_met))
    if method == "conf_weight":
        return mean_by(met, P, n_met, P.max(1))
    if method == "light_mean":
        key, uniq = pd.factorize(pd.Series([f"{m}|{l}" for m, l in zip(met, light)]))
        owner = np.array([int(u.split("|")[0]) for u in uniq])
        return mean_by(owner, mean_by(key, P, len(uniq)), n_met)
    if method == "majority":
        votes = np.zeros((n_met, K)); np.add.at(votes, (met, P.argmax(1)), 1)
        return votes + 1e-3 * mean_by(met, P, n_met)
    raise ValueError(method)


def f1_acc(y, p, w=None):
    """Accuracy and macro-F1 over the true classes; integer labels, optional weights."""
    w = np.ones(len(y)) if w is None else w
    K = int(max(y.max(), p.max())) + 1
    tp = np.bincount(y, weights=w * (y == p), minlength=K); t = np.bincount(y, weights=w, minlength=K); q = np.bincount(p, weights=w, minlength=K)
    k = t > 0
    return float((w * (y == p)).sum() / w.sum()), float((2 * tp[k] / np.maximum(t[k] + q[k], 1e-12)).mean())


class Boot:
    """The same 10,000 resamples of falls for every system and level, so that differences are paired."""

    def __init__(self, falls, B):
        self.uniq = sorted(set(falls)); self.ix = {f: i for i, f in enumerate(self.uniq)}; n = len(self.uniq)
        self.W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B).astype(float)

    def dist(self, y, p, falls, w):
        c = np.array([self.ix[f] for f in falls]); n = len(self.uniq); K = int(max(y.max(), p.max())) + 1
        A = np.zeros((n, K)); T = np.zeros((n, K)); Q = np.zeros((n, K))
        np.add.at(A, (c, y), w * (y == p)); np.add.at(T, (c, y), w); np.add.at(Q, (c, p), w)
        tp, t, q = self.W @ A, self.W @ T, self.W @ Q
        f1 = np.where(t > 0, 2 * tp / np.maximum(t + q, 1e-12), np.nan)
        return tp.sum(1) / t.sum(1), np.nanmean(f1, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--with-improved", action="store_true", help="add the setup chosen in steps 2-3 (I_final_s<seed>) as a further model")
    ap.add_argument("--bootstrap", type=int, default=10_000)
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    choice_file, done_file = out / "choice.json", out / "test_scores.csv"
    part = "test" if a.test else "val"
    if a.test and not choice_file.exists():
        raise SystemExit("No choice.json: choose on the validation falls first (run without --test).")
    if not a.test and done_file.exists():
        raise SystemExit("The test falls were already scored with the saved choice. Choosing again now would use the test result.")

    split = pd.read_csv(Path(a.splits) / f"pairing_min50_seed{a.seed}.csv", dtype=str, keep_default_na=False)
    full = pd.read_csv(Path(a.splits) / f"pairing_all_seed{a.seed}.csv", dtype=str, keep_default_na=False)
    group_of = dict(zip(full.fine_label, full.coarse_label))
    fine, coarse = sorted(split.fine_label.unique()), sorted(split.coarse_label.unique())
    img = split[split.split == part].reset_index(drop=True)
    mets = img.drop_duplicates("meteorite_id").reset_index(drop=True)
    mi = {m: i for i, m in enumerate(mets.meteorite_id)}
    met = img.meteorite_id.map(mi).to_numpy()
    n_img = np.bincount(met)
    labs = {"fine": fine, "coarse": coarse}
    Y = {l: img[f"{l}_label"].map({v: i for i, v in enumerate(labs[l])}).to_numpy() for l in labs}
    YM = {l: mets[f"{l}_label"].map({v: i for i, v in enumerate(labs[l])}).to_numpy() for l in labs}
    print(f"{part}: {len(img)} images, {len(mets)} meteorites, {img.group_id.nunique()} falls; {np.mean(n_img > 1):.0%} of the meteorites have more than one image")
    names = run_names(a.seed)
    if a.with_improved:
        names["swin_improved"] = f"I_final_s{a.seed}"
    models = load_models(runs, names, part, img, fine, coarse, group_of)
    if not models:
        raise SystemExit("no predictions found")

    def fused(level, weights):
        return sum(w * models[m][level] for m, w in weights.items())

    def met_pred(level, weights, method):
        return combine_images(fused(level, weights), met, img.illumination.to_numpy(), len(mets), method).argmax(1)

    if not a.test:
        choice = {"seed": a.seed, "criterion": "validation macro-F1 per meteorite", "models": list(models), "systems": {}}
        tried = []
        for level in ("fine", "coarse"):
            def best(cands):
                rows = []
                for k, (w, meth) in enumerate(cands):
                    acc, f1 = f1_acc(YM[level], met_pred(level, w, meth))
                    rows.append((round(f1, 10), round(acc, 10), -len(w), -METHODS.index(meth), -k, w, meth))
                    tried.append({"level": level, "weights": json.dumps(w), "method": meth, "val_macro_f1": f1, "val_accuracy": acc})
                return max(rows, key=lambda r: r[:5])
            for m in models:
                r = best([({m: 1.0}, meth) for meth in METHODS])
                choice["systems"][f"{level}|{m}"] = {"weights": r[5], "method": r[6], "val_macro_f1": r[0], "val_accuracy": r[1]}
            single = max((k for k in choice["systems"] if k.startswith(level)), key=lambda k: (choice["systems"][k]["val_macro_f1"], choice["systems"][k]["val_accuracy"]))
            choice[f"best_single_{level}"] = single.split("|")[1]
            if len(models) > 1:
                names = list(models)
                grid = [dict((n, g / 4) for n, g in zip(names, c) if g) for c in itertools.product(range(5), repeat=len(names)) if sum(c) == 4]
                r = best([(w, meth) for w in grid for meth in METHODS])
                choice["systems"][f"{level}|combined"] = {"weights": r[5], "method": r[6], "val_macro_f1": r[0], "val_accuracy": r[1]}
        choice["settings_tried"] = len(tried)
        choice_file.write_text(json.dumps(choice, indent=2))
        pd.DataFrame(tried).to_csv(out / "validation_all_settings.csv", index=False)
        for k, v in choice["systems"].items():
            print(f"  {k:22s} {v['method']:12s} {v['weights']}  val macro-F1 {v['val_macro_f1']:.3f}  accuracy {v['val_accuracy']:.3f}")
        print(f"{len(tried)} settings compared on validation; choice saved to {choice_file}")
        return

    choice = json.loads(choice_file.read_text())
    if set(choice["models"]) - set(models):
        raise SystemExit(f"test predictions missing for {set(choice['models']) - set(models)}")
    boot, rows, dists, preds = Boot(img.group_id, a.bootstrap), [], {}, mets[["meteorite_id", "group_id", "fine_label", "coarse_label"]].copy()
    for key, c in choice["systems"].items():
        level, name = key.split("|")
        pi = fused(level, c["weights"]).argmax(1)
        pm = met_pred(level, c["weights"], c["method"])
        preds[f"{level}_{name}"] = [labs[level][k] for k in pm]
        for unit, y, p, falls, w in (("image", Y[level], pi, img.group_id, np.ones(len(img))), ("one_view", Y[level], pi, img.group_id, 1 / n_img[met]),
                                     ("all_views", YM[level], pm, mets.group_id, np.ones(len(mets)))):
            acc, f1 = f1_acc(y, p, w); da, df = boot.dist(y, p, falls, w); dists[(level, name, unit)] = (da, df, acc, f1)
            (al, ah), (fl, fh) = ev.ci(da), ev.ci(df)
            rows.append({"level": level, "system": name, "unit": unit, "n": int(round(w.sum())), "accuracy": acc, "acc_low": al, "acc_high": ah,
                         "macro_f1": f1, "f1_low": fl, "f1_high": fh, "method": c["method"], "weights": json.dumps(c["weights"])})
    comp = []
    for level in ("fine", "coarse"):
        s = choice[f"best_single_{level}"]
        pairs = [((level, s, "all_views"), (level, s, "one_view"), "all images vs one image, best single model")]
        if f"{level}|combined" in choice["systems"]:
            pairs += [((level, "combined", "all_views"), (level, s, "all_views"), "combined models vs best single model, all images"),
                      ((level, "combined", "all_views"), (level, s, "one_view"), "combined models and all images vs best single model and one image")]
        for x, y, txt in pairs:
            for k, met_name in ((0, "accuracy"), (1, "macro_f1")):
                d = dists[x][k] - dists[y][k]; lo, hi = ev.ci(d)
                comp.append({"level": level, "comparison": txt, "best_single": s, "metric": met_name, "difference": dists[x][k + 2] - dists[y][k + 2],
                             "low": lo, "high": hi, "p_bootstrap": float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())))})
    comp = pd.DataFrame(comp); comp["p_holm"] = ev.holm(comp.p_bootstrap)
    pd.DataFrame(rows).round(4).to_csv(done_file, index=False); comp.round(4).to_csv(out / "test_comparisons.csv", index=False); preds.to_csv(out / "test_meteorite_predictions.csv", index=False)
    print(pd.DataFrame(rows)[["level", "system", "unit", "n", "accuracy", "acc_low", "acc_high", "macro_f1", "f1_low", "f1_high"]].round(3).to_string(index=False))
    print(comp.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
