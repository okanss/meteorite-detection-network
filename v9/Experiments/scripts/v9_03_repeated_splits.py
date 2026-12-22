#!/usr/bin/env python3
"""v9 brief, item 7.3: repeated observations across the three fall-disjoint test sets (32 types, after exclusions).
For each unit (image, meteorite, recorded fall): pooled predictions over the three test sets, unique units, and how often a unit recurs.
Also the overlap between test sets of different splits, and between the test set of one split and the validation set of another.
Output: v9/Statistical_Analysis/Repeated_Split_Analysis.csv (and _Overlap.csv)."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent; V9 = HERE.parents[1]; V7 = V9.parent / "v7"; OUT = V9 / "Statistical_Analysis"
M = pd.read_csv(V7 / "Split_Manifest.csv", dtype=str, keep_default_na=False); M = M[(M.subset == "min50") & (M.excluded_reason == "")]
fd = [f"fall_disjoint_seed{s}" for s in range(3)]; rows = []
for unit, col in (("image", "image_id"), ("meteorite", "meteorite_id"), ("recorded fall", "fall_group_id")):
    per = [set(M.loc[M[c] == "test", col]) for c in fd]; pooled = sum(len(x) for x in per); u = set().union(*per)
    times = pd.Series([sum(x in p for p in per) for x in u])
    rows.append({"unit": unit, "test_set_sizes": " / ".join(str(len(p)) for p in per), "pooled_predictions": pooled, "unique_units": len(u),
                 "units_tested_once": int((times == 1).sum()), "units_tested_twice": int((times == 2).sum()), "units_tested_three_times": int((times == 3).sum()),
                 "share_of_pooled_predictions_on_repeated_units": round(1 - (times == 1).sum() / pooled, 4), "all_units_of_this_kind": M[col].nunique()})
R = pd.DataFrame(rows); R.to_csv(OUT / "Repeated_Split_Analysis.csv", index=False); print(R.to_string(index=False))
ov = []
for i in range(3):
    for j in range(3):
        if i == j: continue
        for a, b in (("test", "test"), ("test", "val")):
            ti = M[M[fd[i]] == a]; vj = set(M.loc[M[fd[j]] == b, "fall_group_id"])
            ov.append({"images_of": f"split {i+1} {a}", "also_in": f"split {j+1} {b}", "share_of_images": round(ti.fall_group_id.isin(vj).mean(), 4), "share_of_falls": round(pd.Series(ti.fall_group_id.unique()).isin(vj).mean(), 4)})
O = pd.DataFrame(ov); O.to_csv(OUT / "Repeated_Split_Overlap.csv", index=False); print(O.to_string(index=False))
