#!/usr/bin/env python3
"""The Swin + VLM rule of v6, reproduced on the fall-disjoint split (seed 0, label-masked images). Needs no GPU.

Same four rules and the same criterion as in December (runpod_results/combination_analysis.py):
  vlm      the VLM answer
  group    the VLM answer, but the Swin fine type when the group of the VLM type differs from the Swin group
  offlist  the VLM answer, but the Swin fine type when the VLM answer is not one of the 32 types
  both     the Swin fine type when either condition holds
Criterion: validation accuracy per image; ties: the earlier rule. Step 1 writes choice.json from the validation falls;
step 2 (--test) reads it and never chooses again. "swin" alone is reported next to the rules, and a hybrid is only
worth using if it beats Swin alone.
Swin answers are the official ones (argmax of the mean patch logits, as in test_predictions.csv and in v6). A first version
used the mean patch probabilities by mistake; its output is kept in analysis/hybrid_probmean_superseded.

    python3 12_hybrid_rule.py --runs RUNS --splits splits --out analysis/hybrid
    python3 12_hybrid_rule.py --runs RUNS --splits splits --out analysis/hybrid --test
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

warnings.filterwarnings("ignore", message="y_pred contains classes")
RULES = ["vlm", "group", "offlist", "both"]
SWINS = {"patch": "S_E5_masked_B0", "whole": "S_resizeA_masked_B0"}


def load(runs, splits, part):
    S = pd.read_csv(splits / "pairing_min50_seed0.csv", dtype=str, keep_default_na=False)
    full = pd.read_csv(splits / "pairing_all_seed0.csv", dtype=str, keep_default_na=False)
    g = dict(zip(full.fine_label, full.coarse_label)); known = set(S.fine_label)
    d = S[S.split == part].set_index("image_id")
    a = pd.read_csv(runs / f"V_masked_B0_{part}" / "answers_scored.csv", dtype=str, keep_default_na=False).set_index("image_id")
    d["vlm"] = a.pred_exact.reindex(d.index).replace("", "<none>")
    assert (a.true_label.reindex(d.index) == d.fine_label).all() and d.vlm.notna().all()
    for k, r in SWINS.items():
        z = np.load(runs / r / f"{part}_logits.npz", allow_pickle=True)
        pos = {i: n for n, i in enumerate(z["image_id"])}; ix = [pos[i] for i in d.index]
        d[f"{k}_fine"] = np.array(z["fine_labels"])[z["fine_logit_mean"][ix].argmax(1)]
        d[f"{k}_coarse"] = np.array(z["coarse_labels"])[z["coarse_logit_mean"][ix].argmax(1)]
    d["vlm_group"] = d.vlm.map(lambda x: g.get(x, "?")); d["off"] = ~d.vlm.isin(known)
    return d, g


def apply(rule, d, k):
    mis = d.vlm_group != d[f"{k}_coarse"]
    c = {"vlm": mis & False, "group": mis, "offlist": d.off, "both": mis | d.off}[rule]
    return d.vlm.where(~c, d[f"{k}_fine"]), c


def main():
    ap = argparse.ArgumentParser()
    for x in ("--runs", "--splits", "--out"):
        ap.add_argument(x, required=True)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); cf = out / "choice.json"
    if a.test and not cf.exists():
        raise SystemExit("choose on validation first")
    if not a.test and (out / "test_scores.csv").exists():
        raise SystemExit("already scored on test; the choice is final")
    part = "test" if a.test else "val"
    d, g = load(Path(a.runs), Path(a.splits), part); labels = sorted(set(d.fine_label)); t = d.fine_label
    rows, pred = [], {}
    for k in SWINS:
        for name in RULES + ["swin"]:
            p, c = (d[f"{k}_fine"], d.off & False) if name == "swin" else apply(name, d, k)
            pred[(k, name)] = p; m = ev.metric_point(t, p, labels); b = ev.bootstrap_acc_f1(t, p, d.group_id, labels)
            grp = p.map(lambda x: g.get(x, "?"))
            rows.append({"swin": k, "rule": name, "n": len(d), "replaced": int(c.sum()), "accuracy": m["accuracy"], "acc_low": ev.ci(b["accuracy"])[0], "acc_high": ev.ci(b["accuracy"])[1],
                         "macro_f1": m["macro_f1"], "f1_low": ev.ci(b["macro_f1"])[0], "f1_high": ev.ci(b["macro_f1"])[1], "group_accuracy": float((grp == d.coarse_label).mean())})
    T = pd.DataFrame(rows); print(T.round(3).to_string(index=False))
    if not a.test:
        ch = {k: max(RULES, key=lambda r: (round(float((pred[(k, r)] == t).mean()), 6), -RULES.index(r))) for k in SWINS}
        cf.write_text(json.dumps({"criterion": "validation accuracy per image", "chosen": ch, "validation": T.round(7).to_dict("records")}, indent=1))
        T.round(7).to_csv(out / "validation_scores.csv", index=False); print("chosen:", ch); return
    ch = json.loads(cf.read_text())["chosen"]; T["chosen_on_validation"] = [ch[r.swin] == r.rule for r in T.itertuples()]
    comp, doc = [], []
    for k in SWINS:
        p, c = apply(ch[k], d, k); v, s = d.vlm, d[f"{k}_fine"]
        doc.append({"swin": k, "rule": ch[k], "replaced": int(c.sum()), "corrected": int((c & (p == t) & (v != t)).sum()), "spoiled": int((c & (p != t) & (v == t)).sum()),
                    "still_wrong": int((c & (p != t) & (v != t)).sum()), "kept": int((~c).sum()), "kept_correct": int((~c & (v == t)).sum())})
        for other, q in (("vlm", v), ("swin", s)):
            r = ev.paired_bootstrap(t, p, q, d.group_id, labels)
            for m in r:
                comp.append({"swin": k, "comparison": f"hybrid ({ch[k]}) - {other}", "metric": m, **r[m]})
    C = pd.DataFrame(comp); C["p_holm"] = ev.holm(C.p_bootstrap)
    T.round(7).to_csv(out / "test_scores.csv", index=False); C.round(7).to_csv(out / "test_comparisons.csv", index=False); pd.DataFrame(doc).to_csv(out / "test_replacements.csv", index=False)
    d.assign(**{f"hybrid_{k}": apply(ch[k], d, k)[0] for k in SWINS}).to_csv(out / "test_predictions.csv")
    print(pd.DataFrame(doc).to_string(index=False)); print(C.round(7).to_string(index=False))


if __name__ == "__main__":
    main()
