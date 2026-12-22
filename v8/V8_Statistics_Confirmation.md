# v8 confirmation on three splits (family K)

20 December 2026. Script: `Experiments/scripts/v8_04_confirmation.py` (CPU, about 20 s). Outputs in `Experiments/analysis_v8/`.
Inputs:
- the final v8 results zip `v8_results_20261220_0531.zip`, unpacked to `Experiments/results_20261220_0531/runs`;
- the v7 Swin runs `S_resizeA_masked_B0`, `I_basetest_s1` and `I_basetest_s2`.

## What was compared
- **Chosen system:** T2, the probe on the features of the v7 VLM recipe fused with Swin. It had the highest validation criterion on split 1 (0.416).
  - On splits 2 and 3 the v7 recipe was trained again (10 epochs).
  - The features, the probe and the Swin weight were then chosen on the validation falls of each split, and the test falls were scored once (phase `v8d`).
- **Reference:** the whole-image Swin model of the same split.
- **Test sets:**

| Split | Images | Meteorites |
|---|---|---|
| 1 | 777 | 233 |
| 2 | 778 | 225 |
| 3 | 779 | 220 |

- **Statistics, as in v7 and family J:**
  - 95% intervals from 10,000 bootstrap resamples of falls, with the same resamples for both systems.
  - The exact McNemar test on one answer per meteorite.
  - Three-split averages apply one resample of falls to all three test sets, because the splits share falls.
- **Family K (the confirmation):** the chosen system minus Swin on split 2 and on split 3, at the type and group levels.
  - Holm correction within the family, separately for each unit and metric (2 splits × 2 levels = 4 comparisons).
  - The protocol did not fix this correction. This grouping follows the rules of family J, and it was set after the split 2 and 3 point estimates had been read from Drive.
  - As a check, a second Holm correction also includes the three-split average (6 comparisons). The conclusion is the same under both.
- **Check:** every point estimate equals the score written on Colab. Every Swin value, intervals included, equals the v7 table.

## Type, test (95% intervals)
| System | Split | Accuracy per meteorite | Macro-F1 per meteorite | Accuracy per image | Macro-F1 per image |
|---|---|---|---|---|---|
| Swin, whole image | 1 | 51.9% (44.9–59.0) | 0.321 (0.257–0.380) | 47.5% (41.3–53.9) | 0.316 (0.263–0.363) |
| | 2 | 49.8% (42.9–56.8) | 0.298 (0.241–0.355) | 45.1% (38.7–51.8) | 0.272 (0.229–0.316) |
| | 3 | 51.8% (45.1–58.7) | 0.331 (0.264–0.388) | 46.1% (39.8–52.5) | 0.303 (0.254–0.352) |
| | **average** | **51.2% (46.1–56.6)** | **0.316 (0.269–0.361)** | **46.2% (41.2–51.6)** | **0.297 (0.260–0.334)** |
| Chosen: v7-recipe features + Swin | 1 | 57.1% (49.8–64.4) | 0.393 (0.316–0.456) | 48.3% (42.3–54.7) | 0.322 (0.272–0.370) |
| | 2 | 55.6% (48.5–62.6) | 0.361 (0.295–0.423) | 46.9% (40.9–53.2) | 0.321 (0.268–0.364) |
| | 3 | 52.7% (45.8–60.0) | 0.345 (0.278–0.407) | 43.5% (37.9–49.5) | 0.295 (0.249–0.343) |
| | **average** | **55.1% (49.7–60.7)** | **0.366 (0.314–0.412)** | **46.2% (41.5–51.2)** | **0.313 (0.274–0.349)** |
| Original-model features + Swin (exploratory) | 1 | 53.2% (45.8–60.8) | 0.349 (0.282–0.403) | 46.6% (40.1–53.5) | 0.319 (0.266–0.365) |
| | 2 | 53.8% (46.7–60.9) | 0.355 (0.285–0.411) | 48.1% (41.6–54.8) | 0.305 (0.258–0.351) |
| | 3 | 54.5% (47.6–61.6) | 0.372 (0.297–0.431) | 47.8% (41.8–54.1) | 0.326 (0.277–0.371) |
| | **average** | **53.8% (48.2–59.6)** | **0.358 (0.306–0.397)** | **47.5% (42.2–52.9)** | **0.317 (0.278–0.351)** |

The probe on the v7-recipe features without Swin (descriptive only, not a chosen system) scores as follows:

| Split | Per meteorite | Per image |
|---|---|---|
| 1 | 57.5% | 47.1% |
| 2 | 56.4% | 46.4% |
| 3 | 50.9% | 40.7% |
| **Average** | **55.0%** | **44.7%** |

## Family K: chosen system − Swin, type level
| Split | Unit and metric | Difference (95% interval) | P | Holm P |
|---|---|---|---|---|
| 2 | accuracy per meteorite | +5.8 points (0.4 to 11.0) | 0.039 | 0.156 |
| 2 | macro-F1 per meteorite | +0.064 (−0.001 to 0.124) | 0.055 | 0.219 |
| 2 | accuracy per image | +1.8 points (−1.7 to 5.1) | 0.33 | 0.90 |
| 2 | macro-F1 per image | +0.049 (0.008 to 0.079) | 0.016 | 0.064 |
| 3 | accuracy per meteorite | +0.9 points (−4.5 to 6.5) | 0.81 | 1.00 |
| 3 | macro-F1 per meteorite | +0.013 (−0.051 to 0.086) | 0.63 | 1.00 |
| 3 | accuracy per image | −2.6 points (−6.5 to 1.3) | 0.21 | 0.85 |
| 3 | macro-F1 per image | −0.008 (−0.047 to 0.032) | 0.74 | 1.00 |

McNemar test per meteorite, type level (meteorites only the chosen system got right vs only Swin got right):

| Split | Chosen only | Swin only | P |
|---|---|---|---|
| 2 | 25 | 12 | 0.047 |
| 3 | 21 | 19 | 0.88 |

**Group level:** no difference on either split. The largest is split 3, accuracy per meteorite: 88.6% vs 85.5%, +3.2 points (−1.8 to 8.2), Holm P 0.74.

**Result of the confirmation:**
- **No comparison survives correction.** The smallest Holm P is 0.064 (split 2, type macro-F1 per image).
- **Split 2:** before correction, the chosen system is ahead of Swin per meteorite and in macro-F1 per image.
- **Split 3:** there is no difference, and per image the chosen system is 2.6 points behind.
- The improvement seen on split 1 is therefore not confirmed.

## Summary over three splits (split 1 included, where the system was chosen)
| Type level | Chosen | Swin | Difference (95% interval) | P | Holm P (with family K) |
|---|---|---|---|---|---|
| Accuracy per meteorite | 55.1% | 51.2% | +3.9 points (0.5 to 7.3) | 0.027 | 0.16 |
| Macro-F1 per meteorite | 0.366 | 0.316 | +0.050 (0.006 to 0.089) | 0.022 | 0.13 |
| Accuracy per image | 46.2% | 46.2% | 0.0 points (−2.6 to 2.5) | 0.99 | 1.00 |
| Macro-F1 per image | 0.313 | 0.297 | +0.016 (−0.010 to 0.040) | 0.22 | 1.00 |

- **Per meteorite:** the average gain is about 4 points (0.05 in macro-F1). Its interval excludes zero before correction but not after.
- **Per image:** there is no gain.
- **Group level:** the averages are equal within 1 point for accuracy and 0.02 for macro-F1. The chosen system has 87.6% per meteorite and 83.5% per image; Swin has 86.7% and 83.2%.
- **Caution:** split 1 is where the system was chosen, so this summary is not a confirmation by itself.

## Exploratory: features of the original model (no fine-tuning)
T2 on the original model's features fused with Swin was run on all three splits in v8a (protocol, T2). It is not part of the confirmation, and its P values are uncorrected.
- **Against Swin:**
  - three-split average: +2.7 points per meteorite (−0.4 to 5.9), +0.042 macro-F1 per meteorite (0.005 to 0.070), +1.2 points per image (−1.1 to 3.6);
  - split 2: +3.0 points per image (0.8 to 5.1, P 0.009).
- **Against the chosen system:**
  - three-split average: no clear difference (chosen +1.3 points per meteorite, −1.2 per image);
  - split 3: the chosen system is 4.2 points lower per image (−7.5 to −1.0, P 0.011).
- **Reading:** across three splits, the features of the model fine-tuned with the v7 recipe (10 epochs, about 11 A100 hours per split) are not clearly better than the original model's features once both are fused with Swin.

## What this means for the claim
- **Supported:**
  - fusing the VLM's internal features with Swin gives at most a small gain per meteorite, about 4 points (0.05 macro-F1) on average over the three splits;
  - the gain is not significant after correction and is not confirmed on split 3;
  - there is no gain per image and none at the group level.
- **Not supported:**
  - that the VLM, alone or combined, is better than the whole-image Swin model on unseen falls;
  - that fine-tuning the VLM is needed for the small fused gain.

## Limits
- **Overlap between splits:** 42–44% of the test images of each split are validation images of another split (stated in the protocol in advance). The three splits are therefore not independent repetitions.
- **Interval width:** macro-F1 per meteorite has intervals of about ±0.06 per split.
- **Split 2 training:** it was interrupted after epoch 8 and resumed from the saved checkpoint (protocol note 4).
- **T4b** is still not run; it awaits O.U.'s approval of the type descriptions.

## Files
| File | Content |
|---|---|
| `analysis_v8/v8_Confirmation_Results.csv` | 64 rows: Swin, chosen, probe alone and original-model probe + Swin; per split and three-split average; type and group; accuracy and macro-F1; per image and per meteorite; 95% intervals |
| `analysis_v8/v8_Confirmation_Statistics.csv` | 96 rows: family K, the three-split summary and the exploratory comparisons; bootstrap P, Holm P (family K, and family K with the average), McNemar counts per split |
