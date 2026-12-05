#!/usr/bin/env python3
"""Collect the results of several runs into one table (CPU only).

    python3 summarize.py runs/* --out summary.csv
    python3 summarize.py runs/swin_all runs/swin_e09 --restrict splits/swin_min50.csv   # same 885 test images
    python3 summarize.py runs/swin_min100 runs/swin_e09 --restrict splits/swin_min100.csv  # same 762 images

--restrict scores every run only on the test images of the given split file. This puts runs with different
class filters on the same images:
- the unfiltered model on the 885 images of the reported test set;
- the >= 50 model on the 762 test images of the >= 100 types.

Each run folder needs test_predictions.csv (written by every script here) and manifest.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--restrict", default=None, help="split CSV; keep only its test images")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    keep = None
    if args.restrict:
        r = common.load_split(args.restrict)
        keep = set(r.loc[r["split"] == "test", "image_id"])

    rows = []
    for run in args.runs:
        run = Path(run)
        pred_file = run / "test_predictions.csv"
        if not pred_file.exists():
            print(f"skip {run}: no test_predictions.csv")
            continue
        man = json.loads((run / "manifest.json").read_text()) if (run / "manifest.json").exists() else {}
        a = man.get("args", {})
        epochs = "" if a.get("eval_only") else a.get("epochs", "")
        if (run / "train_manifest.json").exists():          # VLM: epochs come from the training run
            epochs = json.loads((run / "train_manifest.json").read_text()).get("epochs", "")
        pred = pd.read_csv(pred_file, dtype=str, keep_default_na=False)
        if keep is not None:
            pred = pred[pred["image_id"].isin(keep)]
        row = {"run": run.name, "script": man.get("script", ""), "split": man.get("split_file", ""),
               "epochs": epochs, "input": a.get("input", a.get("recipe", "")),
               "checkpoint_epoch": man.get("metrics", {}).get("checkpoint_epoch", ""), "n_test": len(pred)}
        for level in ("coarse", "fine"):
            t, p = f"true_{level}_label", f"pred_{level}_label"
            if t in pred.columns and len(pred):
                # Macro-F1 over the types present in the test images, so restricted comparisons are fair.
                # (For the full 885-image Swin test set this equals the notebook's macro-F1.)
                m = common.classification_metrics(pred[t], pred[p])
                row.update({f"{level}_acc": m["accuracy"], f"{level}_macro_f1": m["macro_f1_true_labels"],
                            f"{level}_weighted_f1": m["weighted_f1"]})
        timing = man.get("metrics", {}).get("timing")
        if timing:
            row["ms_per_image"] = timing["ms_per_image_median"]
        rows.append(row)

    table = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(table.to_string(index=False))
    if args.out:
        table.to_csv(args.out, index=False)
        print("written", args.out)


if __name__ == "__main__":
    main()
