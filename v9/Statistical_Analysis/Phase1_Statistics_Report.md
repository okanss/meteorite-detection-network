# Phase 1 statistics: comparisons, selective classification, calibration (v9)

20 December 2026. Saved predictions only; no model was retrained. Scripts in `Experiments/scripts/`: `Fall_Balanced_Evaluation.py`, `v9_04_statistics.py`, `v9_05_selective.py`. See also `Fall_Balanced_Evaluation_Summary.md`.

## 1. Statistical comparisons (`Statistical_Comparisons.csv`)
Every principal comparison now has these columns:
- the effect size (difference);
- the unadjusted 95% bootstrap interval and P (paired bootstrap of falls);
- the Holm-adjusted P, with its family and the number of comparisons in the Holm group;
- a Bonferroni-adjusted (simultaneous) interval at level 1 − 0.05/m;
- a fall-aware permutation P: whole falls are swapped between the two models, and a fall that appears in several splits is swapped in all of them;
- the exact McNemar test per meteorite, as a secondary analysis that assumes independent meteorites.

The v7 families C–H and the v8 family J are carried over from their result tables with the same columns (marked in `source`).

- **Permutation vs bootstrap:** the two P values agree closely (rank correlation 0.994). In 5 of 150 recomputed rows the two fall on opposite sides of 0.05 unadjusted. All are borderline (0.04–0.07), and none is significant after Holm correction either way.
- **Unadjusted interval vs corrected P:**
  - for the v8 combination against Swin per meteorite (three-split mean), the unadjusted interval is 0.5 to 7.3 points and excludes zero;
  - the Holm P is 0.16 (6 comparisons in family K), and the Bonferroni interval is −0.8 to 8.6 points, which includes zero;
  - the manuscript must therefore describe this as "an interval that excludes zero before correction for multiple testing, but not after".

## 2. Selective classification (`Selective_Classification_Results.csv`, `Selective_Curves.csv`, `Selective_By_Group.csv`)
Rules as in v7:
- the temperature and the operating point are chosen on the validation falls (95% right broad groups, 80% right types);
- one confidence per meteorite.

Values are means of three splits with intervals from 10,000 bootstrap resamples of falls.

| Model, broad group | Coverage at the operating point | Accuracy there | Accuracy at 80% coverage | AURC |
|---|---|---|---|---|
| Swin, whole image | 80.3% (76.0–84.5) | 95.6% (93.4–97.5) | 95.7% (92.6–98.0) | 0.024 (0.016–0.037) |
| fall-balanced | 79.0% (74.7–83.0) | 95.1% (92.7–97.2) | 95.0% (91.2–97.3) | 0.027 |
| Swin, balanced | 83.2% (79.4–86.6) | 95.7% (93.6–97.5) | 96.1% (93.8–98.0) | 0.023 |
| VLM features + Swin (v8) | 82.3% (78.3–85.9) | 97.0% (95.2–98.5) | 97.1% (94.7–98.7) | 0.019 |

**The selective classifier withholds difficult groups.** Whole-image Swin, broad groups, at the validation-selected operating point, all three test sets pooled:

| True broad group | Meteorites | Withheld | Accuracy, all | Accuracy, answered |
|---|---|---|---|---|
| Carbonaceous chondrites | 294 | 6% | 97.3% | 99.6% |
| Achondrites | 212 | 14% | 91.0% | 97.8% |
| Enstatite chondrites | 32 | 31% | 55.8% | 66.7% |
| Ordinary chondrites | 125 | 50% | 64.9% | 82.4% |
| Stony irons | 15 | 80% | 66.7% | 100% (3 meteorites) |

- **What the 96% depends on:** the overall 96% is reached largely by withholding ordinary chondrites, enstatite chondrites and stony irons. For ordinary and enstatite chondrites, accuracy among the answered meteorites stays far below 95%.
- **Wording for the manuscript:** the classifier is not generally reliable across groups. It is a screening aid that answers mainly for carbonaceous chondrites and achondrites.
- **Further breakdowns:** rejection by type and by the number of training falls of the type is in `Selective_By_Group.csv`.

## 3. Calibration (`Calibration_Results.csv`, `Calibration_Reliability_Bins.csv`)
Per image, mean of three splits. Temperatures are fitted on validation only.

| Model | Level | ECE before → after | Brier before → after | NLL before → after |
|---|---|---|---|---|
| Swin, whole image | group | 0.059 → 0.038 | 0.241 → 0.238 | 0.491 → 0.476 |
| Swin, whole image | type | 0.078 → 0.052 | 0.692 → 0.686 | 1.920 → 1.911 |
| Swin, balanced | type | 0.093 → 0.048 | 0.746 → 0.737 | 2.050 → 2.030 |
| Swin, patches | group | 0.051 → 0.059 | 0.250 → 0.250 | 0.525 → 0.529 |

Temperature scaling lowers the type-level ECE for all three Swin models. For broad groups it helps the whole-image models but slightly worsens the patch model. The confidence scores are not well calibrated probabilities before scaling, and the manuscript should say so.
