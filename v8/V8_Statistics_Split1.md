# v8 statistics on split 1 (family J and look-alike pairs)

19 December 2026. Script: `Experiments/scripts/v8_03_statistics.py` (CPU, about 20 s). Outputs in `Experiments/analysis_v8/`.
Inputs: the v8 results zip `v8_results_20261218_2322.zip` (unpacked to `Experiments/results_20261218_2322/runs`), T1 (`Experiments/results_local/T1_fusion`), and the v7 runs `V_masked_B0_only32_test` and `S_resizeA_masked_B0`.

## What was compared
- **Test set:** split 1 (fall-disjoint seed 0), 777 test images of 233 meteorites, 32 types, labels covered.
- **References (v7, unchanged):**
  - the v7 VLM with answers limited to the 32 types;
  - the whole-image Swin model.
- **Chosen systems** (one per technique, each chosen on validation falls; T4b is not yet run):
  - T1, the v7 VLM fused with Swin;
  - T2 on four feature sets, each probe fused with Swin at the weight chosen on validation (w = 0 means the probe alone);
  - T3, T4a and T5.
- **Statistics, as in v7:**
  - 95% intervals from 10,000 bootstrap resamples of falls; paired comparisons use the same resamples for both systems;
  - exact McNemar test on one answer per meteorite;
  - Holm correction within family J, separately for each unit (image, meteorite) and metric (accuracy, macro-F1): 32 comparisons each (8 techniques × 2 references × type and group).
- **Group of a system:**
  - VLM-based systems: the group of the type answer;
  - Swin: its own group head (as in v7).
- **Swin's answer per meteorite:** the mean of its probabilities without a temperature (as in v7). T1's own table used a temperature, so its Swin F1 per meteorite is 0.3206 against 0.3208 here.
- **Check:** every v8 point estimate equals the score written on Colab. For Swin only the per-image values were checked, for the reason above.

## Type, split 1 test (95% intervals)
| System | Accuracy per meteorite | Macro-F1 per meteorite | Accuracy per image | Macro-F1 per image |
|---|---|---|---|---|
| v7 VLM, 32 types (reference) | 54.1% (46.7–61.5) | 0.335 (0.274–0.395) | 45.9% (39.6–52.5) | 0.303 (0.254–0.349) |
| Swin, whole image (reference) | 51.9% (44.9–59.0) | 0.321 (0.257–0.380) | 47.5% (41.3–53.9) | 0.316 (0.263–0.363) |
| T1: v7 VLM + Swin | 57.1% (49.8–64.4) | 0.353 (0.295–0.414) | 48.5% (41.8–55.4) | 0.308 (0.257–0.357) |
| T2: original-model features + Swin | 53.2% (45.8–60.8) | 0.349 (0.282–0.403) | 46.6% (40.1–53.5) | 0.319 (0.266–0.365) |
| **T2: v7 fine-tuned features + Swin** | **57.1% (49.8–64.4)** | **0.393 (0.316–0.456)** | **48.3% (42.3–54.7)** | **0.322 (0.272–0.370)** |
| T2: T3 features + Swin | 53.2% (45.9–60.9) | 0.331 (0.267–0.389) | 44.9% (38.8–51.5) | 0.300 (0.249–0.347) |
| T2: T5 features (Swin weight 0) | 54.9% (47.9–62.2) | 0.361 (0.284–0.419) | 46.3% (40.5–52.7) | 0.300 (0.252–0.347) |
| T3: balanced, 3 epochs | 44.2% (37.1–51.5) | 0.297 (0.234–0.355) | 33.6% (28.4–39.3) | 0.251 (0.208–0.291) |
| T4a: T3 + look-alike questions | 47.6% (40.8–54.9) | 0.309 (0.248–0.364) | 36.0% (30.8–41.9) | 0.250 (0.209–0.293) |
| T5: reinforcement fine-tuning | 55.8% (48.9–62.7) | 0.357 (0.295–0.416) | 44.4% (38.6–50.5) | 0.290 (0.248–0.337) |

The probes alone (descriptive only, not chosen systems): v7 fine-tuned features 57.5% / F1 0.401 per meteorite and 47.1% per image; original-model features 51.5% / 0.340 and 44.1%.

## Family J: what holds after Holm correction
- **No technique is better than either reference** after correction, at the type or group level, per image or per meteorite. Smallest corrected P for an improvement: 0.18 (T1 vs the v7 VLM, group macro-F1 per image).
- **T3 and T4a are worse:**

| Comparison | Level | Unit and metric | Difference (95% interval) | Holm P |
|---|---|---|---|---|
| T3 vs v7 VLM | type | accuracy per image | −12.4 points (−17.1 to −7.8) | 0.006 |
| T3 vs v7 VLM | type | accuracy per meteorite | −9.9 points (−15.8 to −4.3) | 0.032 |
| T3 vs v7 VLM | group | accuracy per image | −6.3 points (−9.4 to −3.2) | 0.011 |
| T3 vs Swin | type | accuracy per image | −13.9 points (−19.2 to −8.5) | 0.006 |
| T3 vs Swin | group | accuracy per image | −8.1 points (−11.3 to −4.9) | 0.006 |
| T4a vs v7 VLM | type | accuracy per image | −9.9 points (−14.4 to −5.6) | 0.006 |
| T4a vs Swin | type | accuracy per image | −11.5 points (−16.0 to −6.8) | 0.006 |

- **Before correction only** (these do not survive Holm):
  - T1 vs Swin, type accuracy per meteorite: +5.2 points (0.8 to 9.5); McNemar 18 vs 6 meteorites, P = 0.023.
  - T1 vs the v7 VLM, type accuracy per image: +2.6 points (0.1 to 5.0).
  - T2 on v7 fine-tuned features + Swin vs Swin, type macro-F1 per meteorite: +0.072 (0.000 to 0.132); accuracy per meteorite +5.2 points (−0.4 to 10.7); McNemar 27 vs 15, P = 0.088.
  - T5 vs the v7 VLM: +1.7 points per meteorite (−2.5 to 6.0) and −1.5 points per image (−4.5 to 1.7); McNemar 13 vs 9 meteorites.
- **Group level, per meteorite:** Swin reaches 89.3% and the v7 VLM 85.8%; the techniques range from 82.4% (T3) to 88.4% (T1). After correction only T3 differs, and only per image (from both references).

## Look-alike pairs: T4a against T3 (exploratory)
The look-alike pairs (`lookalike_pairs.csv`) were taken from Swin's validation confusions (≥ 5). They cover 23 of the 32 types, that is 654 of the 777 test images, so this subset is most of the test set.

| Measure on the 654 images | T3 | T4a | T4a − T3 (95% interval) |
|---|---|---|---|
| Answered with the trained partner type | 16.4% | 17.4% | +1.1 points (−1.9 to 4.1) |
| Answered with any listed look-alike partner | 30.7% | 32.4% | +1.7 points (−1.9 to 5.2) |
| Correct | 33.0% | 36.4% | +3.4 points (−0.5 to 7.2) |

- **The pair questions did not reduce look-alike confusions.** T4a named the partner type slightly more often than T3, not less.
- **Where T4a's gain comes from:** mostly CM2 (84 → 100 of 172 images) and EH3 (9 → 16 of 28).
- **Other types:** on the 9 types without a partner (123 images), T4a is 2.5 points lower than T3 (34.1% vs 36.6%).
- **Other systems:** the v7 VLM, Swin, T1, T2 and T5 name the trained partner on 14–19% of these images, so the confusions are not specific to the VLM.
- **Files:** per-type counts are in `analysis_v8/v8_Lookalike_Per_Type.csv`.

## Limits
- **Single split:** one test split (233 meteorites, 777 images). Intervals for macro-F1 per meteorite are about ±0.06.
- **T4b:** not yet run (awaiting O.U.'s approval of the descriptions).
- **T5:** started from a model already trained on the same images. Its expected reward was about 0.88 at the start.
- **Confirmation:** the confirmation on splits 2 and 3 of the best technique by the validation criterion (T2 on v7 fine-tuned features + Swin) is prepared (`v8d`) and not yet run.

## Files
| File | Content |
|---|---|
| `analysis_v8/v8_Experiment_Results.csv` | every system: type and group, accuracy and macro-F1, per image and per meteorite, 95% intervals (56 rows) |
| `analysis_v8/v8_Statistical_Analysis.csv` | family J: 128 rows (8 techniques × 2 references × 2 levels × 2 units × 2 metrics), bootstrap and Holm P, McNemar counts |
| `analysis_v8/v8_Lookalike_Systems.csv` | partner and correct rates on look-alike types, per system, with intervals |
| `analysis_v8/v8_Lookalike_T4a_vs_T3.csv` | T4a − T3 differences |
| `analysis_v8/v8_Lookalike_Per_Type.csv` | per type: test images, partner answers and correct answers of each system |
