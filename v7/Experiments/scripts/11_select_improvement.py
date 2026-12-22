#!/usr/bin/env python3
"""Improvement steps 2 and 3: choose one training setup on the VALIDATION falls of three splits. Reads no test prediction.

Rule, fixed on 16 December 2026 before any of these runs existed:
  - score = fine macro-F1 per meteorite (mean probability over all images of the meteorite), averaged over the splits 0, 1 and 2;
  - the setup with the highest score wins if it beats the whole-image baseline on at least two of the three splits;
  - otherwise the next best is examined, and if none qualifies the baseline is kept.
Only the winner and the baseline are then scored on the test falls (phase 5 of the queue).

    python3 11_select_improvement.py --runs runs --splits splits --out runs/improve_selection
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

WHOLE, PATCH = ["--input", "resize"], ["--input", "patch"]
SETUPS = {  # name: (run folder per split, image variant, inference options, what is different)
    "base": (["S_resizeA_masked_B0", "I_base_s1", "I_base_s2"], "mask_all", WHOLE, "whole-image Swin, original training (baseline)"),
    "bal": ([f"I_bal_s{s}" for s in range(3)], "mask_all", WHOLE, "falls and types balanced, moderate (powers 0.5)"),
    "balfull": ([f"I_balfull_s{s}" for s in range(3)], "mask_all", WHOLE, "falls and types balanced, full (powers 0)"),
    "aug": ([f"I_aug_s{s}" for s in range(3)], "mask_all", WHOLE, "all rotation angles, zoom, stronger colour changes"),
    "balaug": ([f"I_balaug_s{s}" for s in range(3)], "mask_all", WHOLE, "moderate balancing and the stronger augmentation"),
    "patch": (["S_E5_masked_B0", "S_E5_masked_B0_seed1", "S_E5_masked_B0_seed2"], "mask_all", PATCH, "patch Swin at native resolution (reference)"),
    "scale": ([f"I_scale_s{s}" for s in range(3)], "mask_all_um", PATCH, "patch Swin, all images at 9 um per pixel"),
}


def macro_f1(y, p):
    k = np.unique(y)
    return float(np.mean([2 * ((y == c) & (p == c)).sum() / max((y == c).sum() + (p == c).sum(), 1) for c in k]))


def main():
    ap = argparse.ArgumentParser()
    for k in ("--runs", "--splits", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(3):
        s = pd.read_csv(Path(a.splits) / f"pairing_min50_seed{seed}.csv", dtype=str, keep_default_na=False)
        met = dict(zip(s.image_id, s.meteorite_id)); val = set(s[s.split == "val"].image_id)
        for name, (folders, *_ ) in SETUPS.items():
            z = np.load(runs / folders[seed] / "val_logits.npz", allow_pickle=True)
            ids = [str(i) for i in z["image_id"]]
            if set(ids) != val:
                raise SystemExit(f"{folders[seed]}: the scored images are not the validation images of split {seed}")
            g, uniq = pd.factorize(pd.Series([met[i] for i in ids]))
            r = {"setup": name, "split": seed}
            for level in ("fine", "coarse"):
                P, y = z[f"{level}_prob_mean"], z[f"true_{level}"]
                S = np.zeros((len(uniq), P.shape[1])); np.add.at(S, g, P)
                ym = np.zeros(len(uniq), int); ym[g] = y
                r.update({f"{level}_macro_f1_meteorite": macro_f1(ym, S.argmax(1)), f"{level}_accuracy_meteorite": float((S.argmax(1) == ym).mean()),
                          f"{level}_accuracy_image": float((P.argmax(1) == y).mean()), f"{level}_macro_f1_image": macro_f1(y, P.argmax(1))})
            rows.append(r)
    D = pd.DataFrame(rows)
    key = D.pivot(index="setup", columns="split", values="fine_macro_f1_meteorite")
    mean = key.mean(axis=1).sort_values(ascending=False, kind="stable")
    wins = key.gt(key.loc["base"], axis=1).sum(axis=1)
    chosen = next((n for n in mean.index if n == "base" or (wins[n] >= 2 and mean[n] > mean["base"])), "base")
    D.round(4).to_csv(out / "validation_scores.csv", index=False)
    table = D.groupby("setup").mean(numeric_only=True).drop(columns="split").loc[mean.index]
    table.insert(0, "splits_better_than_base", wins); table["what"] = [SETUPS[n][3] for n in table.index]
    table.round(4).to_csv(out / "validation_summary.csv")
    folders, variant, opts, what = SETUPS[chosen]
    (out / "selection.json").write_text(json.dumps({
        "chosen": chosen, "what": what, "folders": folders, "variant": variant, "options": opts, "baseline_folders": SETUPS["base"][0],
        "criterion": "validation fine macro-F1 per meteorite, mean of splits 0-2; better than the baseline on at least 2 of 3 splits",
        "scores": {n: {"mean": round(mean[n], 4), "per_split": [round(v, 4) for v in key.loc[n]]} for n in mean.index}}, indent=2))
    print(table.drop(columns="what").round(3).to_string())
    print(f"chosen: {chosen} ({what})")


if __name__ == "__main__":
    main()
