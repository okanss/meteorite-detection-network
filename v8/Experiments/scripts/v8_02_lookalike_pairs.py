#!/usr/bin/env python3
"""T4a of V8_Protocol.md: look-alike type pairs from the errors of the whole-image Swin model on the validation images of split 1.

A pair A, B qualifies if Swin named B for images of A, or A for images of B, at least 5 times in total (official prediction:
argmax of the mean logits). Every type with partners gets the partner with the most confusions (ties: alphabetical).
Only validation images are used; nothing of the test falls.

    python3 scripts/v8_02_lookalike_pairs.py --runs V7RUNS --splits splits --out lookalike_pairs.csv
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import v8eval as ev  # noqa: E402

MIN_CONFUSIONS = 5


def main():
    ap = argparse.ArgumentParser()
    for x in ("--runs", "--splits", "--out"):
        ap.add_argument(x, required=True)
    a = ap.parse_args()
    S0 = ev.load_split(a.splits, 0); dv = S0[S0.split == "val"]
    z = np.load(Path(a.runs) / "S_resizeA_masked_B0" / "val_logits.npz", allow_pickle=True)
    pos = {i: n for n, i in enumerate(z["image_id"])}; lab = np.array(z["fine_labels"])
    pred = lab[z["fine_logit_mean"][[pos[i] for i in dv.index]].argmax(1)]
    c = Counter(frozenset((t, p)) for t, p in zip(dv.fine_label, pred) if t != p)
    pairs = sorted(((sorted(k), n) for k, n in c.items() if n >= MIN_CONFUSIONS), key=lambda x: (-x[1], x[0]))
    rows = []
    for t in sorted(set(dv.fine_label) | set(lab)):
        cand = sorted(((n, ab[1] if ab[0] == t else ab[0]) for ab, n in pairs if t in ab), key=lambda x: (-x[0], x[1]))
        if cand:
            rows.append({"type": t, "partner": cand[0][1], "confusions": cand[0][0], "all_partners": "; ".join(f"{p} ({n})" for n, p in cand)})
    P = pd.DataFrame(rows); P.to_csv(a.out, index=False)
    print(f"{len(pairs)} pairs with >= {MIN_CONFUSIONS} confusions on {len(dv)} validation images; {len(P)} of 32 types have a partner")
    print(pd.DataFrame([{"A": ab[0], "B": ab[1], "confusions": n} for ab, n in pairs]).to_string(index=False))


if __name__ == "__main__":
    main()
