# v9 results: principal benchmark, split type, labels, exposure and selective classification

**Date:** 22 December 2026. **Status:** draft for the authors. Learning curves, sample diversity and the new NASA records have their own reports (`Learning_Curves/`, `Independent_Evaluation/`).

## Main results
1. **Unseen falls.** Swin recognizes the broad group of 85.3% and the type of 52.2% of the meteorites from falls it has never seen (three fall-disjoint splits, three seeds, labels covered).
2. **Balanced training is a trade.** Balanced Swin is better on broad groups (+2.5 points per meteorite, Holm P = 0.026) and on fall-balanced type macro-F1 (+0.054, Holm P = 0.004), and worse on type accuracy per image (−4.5 points, Holm P < 0.001).
3. **The split type goes with the largest difference.** With identical images, encoding and model, type accuracy per image is 70.3% on an image-level split and 45.6% on unseen falls. The two test sets differ in composition, so the gap is not a pure leakage effect. When every fall counts once, it is 8.4 points in accuracy and not significant after correction (Holm P = 0.30), while the gap in type macro-F1 stays significant (+0.125, Holm P = 0.018).
4. **Exposure has an effect of its own.** On one fixed test set, training on other images of the same meteorites and falls raises type accuracy by 10.5 points per image (Holm P = 0.006).
5. **Printed labels.** No difference was detected between Swin trained with labels visible and labels covered, in any split type. This is not evidence of equality.
6. **DINOv2.** No difference from Swin was detected.

## How to read the statistics
- **Units:** per image; per meteorite (mean probability over its images); fall-balanced (each meteorite weighted by one over the evaluated meteorites of its fall).
- **Intervals:** 95%, from 10,000 bootstrap resamples of recorded falls, not adjusted for multiple testing. An unadjusted interval can exclude zero while the Holm P exceeds 0.05; the Holm P decides. Bonferroni intervals are in the table file.
- **Holm P:** corrected within family, unit and metric (last column of each table gives the number of comparisons).
- **Second test:** a fall-level permutation test for models scored on the same images; a joint resample of all falls for comparisons of different test sets. The two tests disagree about significance in 11 of 180 rows; those results are borderline.
- **Differences** are percentage points for accuracy and units of macro-F1 (0–1).
- **Post hoc** analyses were designed after the results were seen and are marked as such.

## 1. Principal benchmark (B1)
Mean of three fall-disjoint splits and three training seeds, labels covered with the revised masks.

| Model | Unit | Group accuracy, % | Type accuracy, % | Group macro-F1 | Type macro-F1 |
|---|---|---|---|---|---|
| Swin | Per image | 83.0 [79.7, 86.1] | 46.3 [41.3, 51.6] | 0.712 | 0.293 [0.257, 0.327] |
| Swin | Per meteorite | 85.3 [81.7, 88.6] | 52.2 [47.1, 57.3] | 0.759 | 0.330 [0.280, 0.370] |
| Swin | Fall-balanced | 84.3 [80.9, 87.5] | 52.4 [47.6, 57.2] | 0.751 | 0.334 [0.283, 0.373] |
| Swin, balanced | Per image | 83.8 [80.8, 86.5] | 41.8 [37.3, 46.4] | 0.726 | 0.315 [0.275, 0.349] |
| Swin, balanced | Per meteorite | 87.8 [84.8, 90.5] | 51.8 [46.6, 57.1] | 0.789 | 0.377 [0.322, 0.419] |
| Swin, balanced | Fall-balanced | 86.8 [83.7, 89.6] | 52.6 [48.0, 57.2] | 0.785 | 0.388 [0.329, 0.427] |

**Training seeds.** The standard deviation over seeds within a split, for accuracy, is 0.8–2.0 points. Group macro-F1 of Swin varies more (0.049, fall-balanced), because it depends on the few stony irons and enstatite chondrites.

**Balanced Swin minus Swin**

| Metric | Unit | Difference | 95% interval (unadjusted) | P | Holm P | Holm P, second test | Comparisons in the Holm group |
|---|---|---|---|---|---|---|---|
| Group accuracy | Per image | +0.8 | −0.6 to +2.3 | 0.27 | 0.27 | 0.29 | 2 |
| Group accuracy | Per meteorite | +2.5 | +0.5 to +4.7 | 0.013 | 0.026 | 0.033 | 2 |
| Group accuracy | Fall-balanced | +2.5 | +0.6 to +4.5 | 0.013 | 0.026 | 0.026 | 2 |
| Group macro-F1 | Per image | +0.014 | −0.010 to +0.038 | 0.23 | 0.23 | 0.23 | 2 |
| Group macro-F1 | Per meteorite | +0.029 | −0.011 to +0.074 | 0.14 | 0.14 | 0.15 | 2 |
| Group macro-F1 | Fall-balanced | +0.034 | −0.005 to +0.075 | 0.075 | 0.075 | 0.075 | 2 |
| Type accuracy | Per image | −4.5 | −6.8 to −2.1 | < 0.001 | < 0.001 | < 0.001 | 2 |
| Type accuracy | Per meteorite | −0.4 | −2.9 to +2.2 | 0.79 | 0.79 | 0.80 | 2 |
| Type accuracy | Fall-balanced | +0.2 | −2.6 to +2.9 | 0.91 | 0.91 | 0.90 | 2 |
| Type macro-F1 | Per image | +0.022 | −0.000 to +0.042 | 0.053 | 0.11 | 0.20 | 2 |
| Type macro-F1 | Per meteorite | +0.047 | +0.012 to +0.080 | 0.007 | 0.014 | 0.055 | 2 |
| Type macro-F1 | Fall-balanced | +0.054 | +0.017 to +0.085 | 0.002 | 0.004 | 0.024 | 2 |

- Type accuracy per meteorite and fall-balanced: no difference detected.
- Type macro-F1 per meteorite is significant by the bootstrap but not by the permutation test, so it is borderline.

**Compared with the v7 numbers.** The v7 models used the earlier masks, another encoding and one seed. No test was made between the two sets of runs; the table only shows that the principal numbers are similar.

| Model | Unit | Group accuracy v7 → v9, % | Type accuracy v7 → v9, % |
|---|---|---|---|
| Swin | Per image | 83.2 → 83.0 | 46.2 → 46.3 |
| Swin | Per meteorite | 86.7 → 85.3 | 51.2 → 52.2 |
| Swin | Fall-balanced | 85.6 → 84.3 | 51.9 → 52.4 |
| Swin, balanced | Per image | 83.5 → 83.8 | 40.7 → 41.8 |
| Swin, balanced | Per meteorite | 88.3 → 87.8 | 51.3 → 51.8 |
| Swin, balanced | Fall-balanced | 87.3 → 86.8 | 51.9 → 52.6 |

## 2. Split type and printed labels (B2)
Same model (Swin, seed 42) and same encoding everywhere. The image-level result is one split; the other two are means of three splits.

| Split | Unit | Group, visible | Group, covered | Type, visible | Type, covered |
|---|---|---|---|---|---|
| Image-level | Per image | 91.1 | 91.1 | 70.4 | 70.3 |
| Image-level | Per meteorite | 92.2 | 92.3 | 71.5 | 71.7 |
| Image-level | Fall-balanced | 88.5 | 88.9 | 60.7 | 60.3 |
| Meteorite-disjoint | Per image | 89.8 | 90.3 | 63.7 | 64.6 |
| Meteorite-disjoint | Per meteorite | 91.6 | 91.9 | 65.6 | 65.6 |
| Meteorite-disjoint | Fall-balanced | 89.2 | 89.7 | 58.8 | 58.5 |
| Fall-disjoint | Per image | 82.4 | 82.4 | 45.3 | 45.6 |
| Fall-disjoint | Per meteorite | 86.1 | 86.0 | 50.9 | 51.4 |
| Fall-disjoint | Fall-balanced | 85.4 | 85.1 | 51.8 | 51.9 |

### Effects asked for in the brief (6.4)
**Meteorite overlap: image-level minus meteorite-disjoint, labels covered**

| Metric | Unit | Difference | 95% interval (unadjusted) | P | Holm P | Holm P, second test | Comparisons in the Holm group |
|---|---|---|---|---|---|---|---|
| Group accuracy | Per image | +0.7 | −4.4 to +5.8 | 0.78 | 1.00 | 1.00 | 18 |
| Group accuracy | Per meteorite | +0.4 | −4.2 to +4.6 | 0.90 | 1.00 | 1.00 | 18 |
| Group accuracy | Fall-balanced | −0.8 | −5.0 to +3.6 | 0.73 | 1.00 | 1.00 | 18 |
| Type accuracy | Per image | +5.7 | −6.5 to +17.5 | 0.39 | 1.00 | 0.18 | 18 |
| Type accuracy | Per meteorite | +6.1 | −4.7 to +15.8 | 0.31 | 1.00 | 0.58 | 18 |
| Type accuracy | Fall-balanced | +1.8 | −5.1 to +8.8 | 0.60 | 1.00 | 1.00 | 18 |

**Fall overlap: meteorite-disjoint minus fall-disjoint, labels covered**

| Metric | Unit | Difference | 95% interval (unadjusted) | P | Holm P | Holm P, second test | Comparisons in the Holm group |
|---|---|---|---|---|---|---|---|
| Group accuracy | Per image | +7.9 | +2.6 to +12.8 | 0.002 | 0.024 | 0.022 | 18 |
| Group accuracy | Per meteorite | +6.0 | +1.2 to +10.6 | 0.013 | 0.18 | 0.070 | 18 |
| Group accuracy | Fall-balanced | +4.6 | +0.0 to +9.1 | 0.050 | 0.80 | 0.25 | 18 |
| Type accuracy | Per image | +19.0 | +8.6 to +27.7 | < 0.001 | 0.004 | 0.004 | 18 |
| Type accuracy | Per meteorite | +14.2 | +5.6 to +21.7 | 0.002 | 0.033 | 0.004 | 18 |
| Type accuracy | Fall-balanced | +6.6 | −0.6 to +13.7 | 0.069 | 0.97 | 0.29 | 18 |

**Both: image-level minus fall-disjoint, labels covered**

| Metric | Unit | Difference | 95% interval (unadjusted) | P | Holm P | Holm P, second test | Comparisons in the Holm group |
|---|---|---|---|---|---|---|---|
| Group accuracy | Per image | +8.6 | +3.5 to +13.3 | < 0.001 | 0.011 | 0.006 | 18 |
| Group accuracy | Per meteorite | +6.3 | +1.3 to +11.1 | 0.013 | 0.18 | 0.099 | 18 |
| Group accuracy | Fall-balanced | +3.8 | −0.8 to +8.5 | 0.10 | 1.00 | 0.91 | 18 |
| Group macro-F1 | Per image | +0.121 | +0.021 to +0.200 | 0.021 | 0.27 | 0.22 | 18 |
| Group macro-F1 | Per meteorite | +0.072 | −0.025 to +0.151 | 0.13 | 1.00 | 1.00 | 18 |
| Group macro-F1 | Fall-balanced | +0.037 | −0.054 to +0.126 | 0.36 | 1.00 | 1.00 | 18 |
| Type accuracy | Per image | +24.7 | +13.8 to +34.0 | < 0.001 | 0.004 | 0.004 | 18 |
| Type accuracy | Per meteorite | +20.2 | +9.8 to +29.3 | < 0.001 | 0.004 | 0.004 | 18 |
| Type accuracy | Fall-balanced | +8.4 | +1.5 to +15.5 | 0.017 | 0.30 | 0.10 | 18 |
| Type macro-F1 | Per image | +0.247 | +0.136 to +0.274 | < 0.001 | 0.004 | 0.004 | 18 |
| Type macro-F1 | Per meteorite | +0.219 | +0.107 to +0.258 | < 0.001 | 0.004 | 0.004 | 18 |
| Type macro-F1 | Fall-balanced | +0.125 | +0.048 to +0.192 | 0.001 | 0.018 | 0.007 | 18 |

These rows compare different test sets. They are associations with the split type, not causal effects. Section 3 tests exposure on one fixed test set.

**Printed labels: covered minus visible.** The largest accuracy difference is +0.9 points (meteorite-disjoint, type, image). The smallest Holm P over all 36 rows is 0.94. The intervals still allow effects of about ±3 points at most, so small effects cannot be excluded.

**Labels × split type.** Covering the labels changes type accuracy per image by −0.1 points on the image-level split, +0.9 on meteorite-disjoint and +0.3 on fall-disjoint splits. No formal interaction test was run.

**Encoding.** v9 holds the encoding constant, so it gives no new estimate. The v7 re-saving control (Fig. 4c) remains the evidence for the encoding effect.

**The VLM is different.** The v7 result that the VLM loses about half of its type accuracy when numbers are covered (Fig. 4b) concerns another model and is not changed by these Swin runs.

### Where the gap comes from (post hoc)
One recorded fall, MIL 03377, holds 1,010 of the 5,894 benchmark images, all CO3.05. It supplies 17% of the image-level test images, is answered correctly in 94.8% of them, and is never in a fall-disjoint test set.
- Without it, the image-level type accuracy is 65.1% instead of 70.3%. It explains about 5 of the 25 points.
- For falls of 1–9 images, the accuracies are 56.0% (image-level) and 48.3% (fall-disjoint).
- Falls with more than 30 images are never tested in the fall-disjoint splits, and they are the easiest ones in the image-level split (89.7% without MIL 03377).

## 3. Controlled exposure (B3)
One test set (169 images, 116 meteorites, 116 falls) and three training sets of 1,757 images with the same type mix. With one test meteorite per fall, the per-meteorite and fall-balanced units are identical.

| Training includes | Training falls | Group, image | Group, meteorite | Type, image | Type, meteorite |
|---|---|---|---|---|---|
| C1: the meteorite and its fall | 330 | 82.1 [75.0, 88.8] | 87.9 [82.5, 92.8] | 54.6 [46.1, 63.5] | 63.2 [55.2, 71.3] |
| C2: its fall only | 313 | 79.5 [72.0, 86.7] | 84.8 [78.7, 90.2] | 49.7 [41.2, 58.8] | 59.2 [50.9, 67.5] |
| C3: neither | 439 | 76.9 [69.4, 84.1] | 83.3 [77.3, 88.8] | 44.2 [36.0, 52.8] | 52.6 [44.3, 60.6] |

| Comparison | Metric | Unit | Difference | 95% interval | Holm P | Holm P, permutation |
|---|---|---|---|---|---|---|
| C1 − C3 | Group accuracy | image | +5.1 | +1.5 to +9.0 | 0.030 | 0.051 |
| C1 − C3 | Group accuracy | meteorite | +4.6 | +0.6 to +8.9 | 0.12 | 0.19 |
| C1 − C3 | Type accuracy | image | +10.5 | +4.6 to +16.5 | 0.006 | 0.011 |
| C1 − C3 | Type accuracy | meteorite | +10.6 | +3.7 to +17.5 | 0.019 | 0.032 |
| C2 − C3 | Group accuracy | image | +2.6 | −1.3 to +6.7 | 0.22 | 0.25 |
| C2 − C3 | Group accuracy | meteorite | +1.4 | −3.2 to +6.0 | 0.57 | 0.62 |
| C2 − C3 | Type accuracy | image | +5.5 | −0.0 to +11.5 | 0.11 | 0.16 |
| C2 − C3 | Type accuracy | meteorite | +6.6 | +0.0 to +13.5 | 0.12 | 0.19 |
| C1 − C2 | Group accuracy | image | +2.6 | +0.6 to +4.5 | 0.040 | 0.066 |
| C1 − C2 | Group accuracy | meteorite | +3.2 | +0.9 to +5.7 | 0.057 | 0.13 |
| C1 − C2 | Type accuracy | image | +4.9 | +1.5 to +8.5 | 0.030 | 0.051 |
| C1 − C2 | Type accuracy | meteorite | +4.0 | +0.6 to +7.8 | 0.12 | 0.19 |

- **Same meteorite in training (C1 − C3):** a clear gain in type accuracy, by both tests.
- **Same fall only (C2 − C3):** positive but not significant after correction.
- **Borderline (significant by the bootstrap, not by the permutation test):** C1 − C2 in type and group accuracy per image, and C1 − C3 in group accuracy per image.

**Two limits of the design**
- C3 has more training falls (439) than C1 (330) and C2 (313). Greater diversity helps C3, so the exposure effect may be underestimated.
- C2 reaches only 81 of the 116 test falls; for the others, the image budget of their type was already filled.

**Post hoc, by whether C2 reached the fall.** On the 81 falls it reached, C2 − C3 in type accuracy per image is +12.3 points [+5.7, +19.2]. On the other 35 it is −10.7 [−19.0, −3.6], in favor of the more diverse C3. This suggests a fall effect that the planned average dilutes, but it was not planned and needs its own test.

## 4. DINOv2 baseline (B7)
Frozen DINOv2 features with a small classifier (one hidden layer, chosen on validation in all three splits), against Swin with seed 42.

| Unit | Group accuracy, % | Type accuracy, % | Type macro-F1 |
|---|---|---|---|
| Per image | 82.2 [79.1, 85.1] | 44.8 [39.8, 49.9] | 0.286 [0.251, 0.320] |
| Per meteorite | 87.2 [83.9, 90.1] | 52.6 [47.3, 58.1] | 0.335 [0.288, 0.377] |
| Fall-balanced | 86.5 [83.3, 89.5] | 53.1 [48.3, 58.1] | 0.333 [0.288, 0.376] |

| Metric | Unit | Difference | 95% interval (unadjusted) | P | Holm P | Holm P, second test | Comparisons in the Holm group |
|---|---|---|---|---|---|---|---|
| Group accuracy | Per image | −0.3 | −2.3 to +1.9 | 0.83 | 1.00 | 1.00 | 2 |
| Group accuracy | Per meteorite | +1.2 | −1.6 to +4.1 | 0.39 | 0.78 | 0.75 | 2 |
| Group accuracy | Fall-balanced | +1.4 | −1.7 to +4.4 | 0.37 | 0.74 | 0.73 | 2 |
| Group macro-F1 | Per image | −0.001 | −0.041 to +0.042 | 0.97 | 1.00 | 1.00 | 2 |
| Group macro-F1 | Per meteorite | +0.005 | −0.059 to +0.070 | 0.81 | 1.00 | 1.00 | 2 |
| Group macro-F1 | Fall-balanced | +0.008 | −0.058 to +0.073 | 0.76 | 1.00 | 1.00 | 2 |
| Type accuracy | Per image | −0.9 | −3.4 to +1.6 | 0.51 | 1.00 | 1.00 | 2 |
| Type accuracy | Per meteorite | +1.2 | −2.0 to +4.3 | 0.47 | 0.78 | 0.75 | 2 |
| Type accuracy | Fall-balanced | +1.3 | −2.1 to +4.5 | 0.45 | 0.74 | 0.73 | 2 |
| Type macro-F1 | Per image | −0.001 | −0.027 to +0.024 | 0.91 | 1.00 | 1.00 | 2 |
| Type macro-F1 | Per meteorite | +0.010 | −0.024 to +0.046 | 0.52 | 1.00 | 1.00 | 2 |
| Type macro-F1 | Fall-balanced | +0.001 | −0.033 to +0.043 | 0.78 | 1.00 | 1.00 | 2 |

No difference was detected. The intervals allow several points in either direction, so this does not show that the models are equal.

## 5. Five-fold cross-validation (B4)
Every one of the 766 falls is tested once. This is an internal robustness check, not independent confirmation: all falls were examined in earlier work.

| Model | Unit | Group accuracy, % | Type accuracy, % | Type macro-F1 |
|---|---|---|---|---|
| Swin | Per image | 84.2 [80.4, 87.2] | 47.5 [42.8, 51.3] | 0.302 [0.264, 0.315] |
| Swin | Per meteorite | 90.4 [87.1, 93.2] | 56.8 [50.7, 62.0] | 0.356 [0.310, 0.373] |
| Swin | Fall-balanced | 86.9 [84.6, 89.2] | 50.3 [46.9, 53.7] | 0.328 [0.294, 0.354] |
| Swin, balanced | Per image | 83.1 [80.1, 85.4] | 35.6 [27.3, 44.0] | 0.294 [0.257, 0.319] |
| Swin, balanced | Per meteorite | 90.2 [87.2, 92.8] | 44.6 [34.5, 54.1] | 0.365 [0.322, 0.393] |
| Swin, balanced | Fall-balanced | 86.5 [84.2, 88.8] | 48.1 [44.7, 51.5] | 0.363 [0.324, 0.391] |

**MIL 03377 again (post hoc).** Balanced Swin gives the right type for only 7.4% of its 1,010 images, Swin for 52.7%. Without this fall, type accuracy per image is 46.5% (Swin) and 41.4% (balanced). Fall-balanced numbers are the fairer summary here.

## 6. Selective classification (Fig. 6d–f)
A model answers only above a confidence threshold. Temperature and threshold come from validation meteorites (target: 95% correct for groups, 80% for types). Per meteorite, three splits × three seeds.

| Model | Level | Answered, % | Correct among answered, % | Correct at 80% answered, % | Area under risk–coverage | Runs with a threshold |
|---|---|---|---|---|---|---|
| Swin | group | 76.6 [72.2, 80.7] | 95.8 [93.8, 97.4] | 94.7 [90.6, 97.2] | 0.026 [0.018, 0.041] | 9 of 9 |
| Swin | type | 36.3 [31.8, 41.0] | 83.4 [78.1, 88.2] | 59.8 [53.8, 65.5] | 0.243 [0.197, 0.298] | 9 of 9 |
| balanced Swin | group | 80.2 [76.5, 83.7] | 96.0 [94.3, 97.4] | 95.9 [93.1, 97.6] | 0.023 [0.016, 0.037] | 9 of 9 |
| balanced Swin | type | 21.4 [17.9, 24.9] | 84.9 [78.9, 90.1] | 58.9 [52.8, 64.5] | 0.277 [0.228, 0.336] | 8 of 9 |

- One balanced run (split 2, seed 44) never reached the type target on validation. It is left out of the two threshold columns only.
- **The withheld answers are not spread evenly.** Broad-group answers withheld by Swin / balanced Swin:

| True broad group | Meteorites per seed | Withheld, Swin, % | Withheld, balanced, % | Correct among answered, Swin, % | Correct among answered, balanced, % |
|---|---|---|---|---|---|
| Carbonaceous Chondrites | 294 | 6.5 | 7.4 | 99.6 | 98.7 |
| Achondrites | 212 | 17.0 | 15.1 | 98.7 | 97.2 |
| Ordinary Chondrites | 125 | 60.8 | 44.8 | 72.8 | 88.9 |
| Enstatite Chondrites | 32 | 45.8 | 44.8 | 69.2 | 75.5 |
| Stony Irons | 15 | 84.4 | 64.4 | 85.7 | 68.8 |

The high accuracy among answered meteorites is therefore mostly that of carbonaceous chondrites and achondrites. Stony irons are too few for a conclusion.

## 7. Type errors (Fig. 6b, Supplementary matrix)
Of the wrong type answers of Swin on unseen falls, 25% name another petrologic type of the same chemical group, 18% another carbonaceous group, 13% exchange howardites, eucrites and diogenites, 4% exchange H, L and LL, and 34% are in a different broad group. The remaining 6% are other errors within the broad group. The categories are descriptive and were defined for this figure.

## 8. Computing time (B8)
NVIDIA A100-SXM4-40GB, 200 images, one at a time, from reading the file to the answer.

| Model | Mean, ms per image | 95th percentile, ms | Peak GPU memory, GB |
|---|---|---|---|
| Swin | 28.8 | 30.5 | 0.18 |
| VLM features + Swin | 537.2 | 551.3 | 8.77 |

The combination takes about 19 times as long. Its final linear layer was timed with a layer of the same size. Do not compare these times with v7 or v8, which used another A100 type.

## What these results do not show
- **No untouched test set exists.** Every fall was used in earlier work (see `Independent_Evaluation/Independent_Evaluation_Report.md`).
- **The mask audit by human reviewers is still open.** The revised masks rest on an AI-assisted audit, and some images still show their number (for example `DOM10350_2pt5x_ppl`).
- **The Swin + VLM combination was not retrained** on the revised masks. Its numbers come from the saved v8 predictions.
- **Recorded falls are catalog pairing groups.** Unrecorded pairings would make "unseen falls" partly seen.

## Notes for reproducibility
- 74 training runs, all with 20 epochs. Two were interrupted and resumed from their last checkpoint: `B3_C2_seed42` and `B5_lc_s1_d1_f010`.
- Scripts: `v9_10_analysis.py`, `v9_11_followup.py`, `v9_12_reports.py` in `Experiments/scripts/`. Corrections made after the protocol was frozen are listed at the end of `V9_Protocol.md`.
