#!/usr/bin/env python3
"""v9 brief, item 4.2: historical data-exposure audit. For every recorded fall (catalog-defined pairing group), where it has been used
in the experiments of v6-v8: training, validation and test in every split protocol, and the analysis steps that looked at it.

Sources (read only): v7/Split_Manifest.csv (split roles), the SHAP image list of v7 (X_shap_B0/selected_images.csv) and the
documented rules of each selection step (v7 Methods, v8/V8_Protocol.md):
  checkpoint (epoch) selection          validation falls of the split being trained (every model, every split)
  balanced-setup selection (v7)         validation falls of all three fall-disjoint splits (v7 Methods, 'Balanced training')
  model averaging weights (v7)          validation falls of each fall-disjoint split
  Swin-VLM rule (v7, Fig. 2c)           validation images of fall-disjoint split 1
  temperature and confidence thresholds validation falls of each fall-disjoint split
  v8 adaptation choices                 validation falls of split 1 (T1-T5); v8d choices on validation falls of splits 2 and 3
  explainability (SHAP)                 100 test images of split 1
  error analysis (Figs. 5, S1-S4)       test falls of the three fall-disjoint splits
  label/artifact experiments            image-level split (v6 Protocol A) test images; fall-disjoint split 1 test images
Output: v9/Dataset_Audit/Historical_Fall_Exposure_Audit.csv and a summary printed to the console.
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent; V9 = HERE.parents[1]; PROJ = V9.parent; V7 = PROJ / "v7"; OUT = V9 / "Dataset_Audit"
M = pd.read_csv(V7 / "Split_Manifest.csv", dtype=str, keep_default_na=False); M = M[M.excluded_reason == ""]
SHAP = set(pd.read_csv(V7 / "Experiments/results_20261218/runs/X_shap_B0/selected_images.csv", dtype=str).image_id)
PROT = {"image_level_A_32types": "protocolA_min50_split", "image_level_A_alltypes": "protocolA_all_split", **{f"meteorite_disjoint_{s+1}": f"meteorite_disjoint_seed{s}" for s in range(3)},
        **{f"fall_disjoint_{s+1}": f"fall_disjoint_seed{s}" for s in range(3)}}
g = M.groupby("fall_group_id"); R = pd.DataFrame({"meteorites": g.meteorite_id.nunique(), "images": g.size(), "in_32_type_benchmark": g.subset.agg(lambda s: (s == "min50").any())})
for name, col in PROT.items():
    R[name] = g[col].agg(lambda s: "+".join(sorted({x for x in s if x in ("train", "val", "test")})) or "-")
role = lambda col, r: g[col].agg(lambda s: (s == r).any())
fd = [f"fall_disjoint_seed{s}" for s in range(3)]
R["any_training"] = pd.concat([role(c, "train") for c in PROT.values()], axis=1).any(axis=1)
R["any_validation"] = pd.concat([role(c, "val") for c in PROT.values()], axis=1).any(axis=1)
R["any_test"] = pd.concat([role(c, "test") for c in PROT.values()], axis=1).any(axis=1)
R["checkpoint_selection"] = pd.concat([role(c, "val") for c in PROT.values()], axis=1).any(axis=1)
R["balanced_setup_selection_v7"] = pd.concat([role(c, "val") for c in fd], axis=1).any(axis=1)
R["model_averaging_weights_v7"] = R.balanced_setup_selection_v7
R["swin_vlm_rule_v7"] = role(fd[0], "val")
R["temperature_and_thresholds"] = R.balanced_setup_selection_v7
R["v8_adaptation_choices"] = role(fd[0], "val") | role(fd[1], "val") | role(fd[2], "val")
R["explainability_shap"] = g.image_id.agg(lambda s: bool(set(s) & SHAP))
R["error_analysis"] = pd.concat([role(c, "test") for c in fd], axis=1).any(axis=1)
R["label_artifact_experiments"] = role("protocolA_min50_split", "test") | role("protocolA_all_split", "test") | role(fd[0], "test")
R["used_for_evaluation_or_selection"] = R.any_validation | R.any_test
R["untouched"] = ~(R.any_training | R.any_validation | R.any_test)
R["fall_disjoint_roles"] = R[[f"fall_disjoint_{s+1}" for s in range(3)]].agg(" / ".join, axis=1)
R = R.reset_index().rename(columns={"fall_group_id": "recorded_fall_id"}); R.to_csv(OUT / "Historical_Fall_Exposure_Audit.csv", index=False)
B = R[R.in_32_type_benchmark]
print(f"recorded falls: {len(R)} (benchmark: {len(B)})")
for c in ("any_training", "any_validation", "any_test", "used_for_evaluation_or_selection", "untouched", "balanced_setup_selection_v7", "v8_adaptation_choices", "explainability_shap", "error_analysis", "label_artifact_experiments"):
    print(f"  {c:34s} all {int(R[c].sum()):5d}   benchmark {int(B[c].sum()):4d}")
nev = B[~(B[[f"fall_disjoint_{s+1}" for s in range(3)]].apply(lambda r: any(("val" in x or "test" in x) for x in r), axis=1))]
print(f"benchmark falls never in validation or test of a fall-disjoint split: {len(nev)} ({int(nev.images.sum())} images); of these in an image-level or meteorite-disjoint test or validation set: {int(nev.used_for_evaluation_or_selection.sum())}")
print("fall-disjoint role patterns (benchmark):"); print(B.fall_disjoint_roles.value_counts().head(8).to_string())
