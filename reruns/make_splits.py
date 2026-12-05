#!/usr/bin/env python3
"""Write the split files used by every rerun, and check them.

    python3 make_splits.py --dataset-json ../data/antarctic_ts_dataset.json.gz
    python3 make_splits.py --check-swin-predictions /path/to/image_level_predictions.csv

What it writes (to splits/):
    swin_min50.csv     the reported Swin split: 4,129 / 885 / 885 images, 32 types, 5 groups
    swin_min100.csv    the same split restricted to the 20 types with >= 100 images
    swin_all.csv       all 173 types: swin_min50 + densenet_rare; its test set contains the 885
    densenet_rare.csv  the rare-class split behind v4's DenseNet numbers (141 types, 248 test)
    vlm_8020.csv       the single-stage VLM split: 6,048 / 1,512 (seed 3407, no de-duplication)

The Swin splits use only the metadata. They reproduce the original split as long as every image file
was present when the original notebook ran, which the authors have confirmed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

EXPECTED = {
    "swin_min50": {"train": 4129, "val": 885, "test": 885},
    "densenet_rare": {"test": 248},
    "vlm_8020": {"train": 6048, "test": 1512},
}


def summarize(name: str, df: pd.DataFrame) -> str:
    parts = [f"{s} {int((df['split'] == s).sum())}" for s in ("train", "val", "test") if (df["split"] == s).any()]
    return (f"{name:14s} {len(df):5d} images | " + " / ".join(parts) +
            f" | {df['fine_label'].nunique()} types, {df['coarse_label'].nunique()} groups")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-json", default=str(common.HERE.parent / "data" / "antarctic_ts_dataset.json.gz"),
                    help="ANSMET metadata (.json or .json.gz). For vlm_8020, the original run used "
                         "Drive's antarctic_full_dataset.json; both should give the same pairs.")
    ap.add_argument("--out-dir", default=str(common.SPLITS_DIR))
    ap.add_argument("--check-swin-predictions", default=None,
                    help="image_level_predictions.csv of the reported Swin run: checks that its image IDs equal the swin_min50 test set")
    args = ap.parse_args()

    data = common.load_dataset_json(args.dataset_json)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    splits = common.build_swin_splits(data, seed=42)
    splits["vlm_8020"] = common.build_vlm_8020(data, level="fine")

    ok = True
    for name, df in splits.items():
        df.to_csv(out / f"{name}.csv", index=False)
        print(summarize(name, df))
        for s, n in EXPECTED.get(name, {}).items():
            got = int((df["split"] == s).sum())
            if got != n:
                ok = False
                print(f"  !! {name} {s}: expected {n}, got {got}")

    # Nesting checks
    t50 = set(splits["swin_min50"].query("split == 'test'")["image_id"])
    tall = set(splits["swin_all"].query("split == 'test'")["image_id"])
    t100 = set(splits["swin_min100"].query("split == 'test'")["image_id"])
    print(f"nesting: min100 test within min50 test: {t100 <= t50}; min50 test within all test: {t50 <= tall}")

    if args.check_swin_predictions:
        pred = pd.read_csv(args.check_swin_predictions, dtype=str)
        ids = set(pred["image_id"])
        same = ids == t50
        print(f"reported Swin predictions: {len(ids)} images; identical to swin_min50 test set: {same}")
        if not same:
            ok = False
            print("  only in predictions:", sorted(ids - t50)[:10], " only in split:", sorted(t50 - ids)[:10])

    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
