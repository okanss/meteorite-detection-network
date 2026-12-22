# Learning curves over independent falls (B5)

**Date:** 22 December 2026. **Figure:** Fig. 5a–d (`Fall_Learning_Curves.pdf`). **Data:** `Fall_Learning_Curve_Results.csv`, `Fall_Learning_Curve_Fits.csv`, `v9_posthoc_Subset_Composition.csv`.

## Answer in short
- Accuracy rises with the number of training falls at both levels, and is still rising slightly at the largest size available.
- Part of the early rise probably comes from one very large fall that is in every subset, so the shape of the curve should not be read as the effect of falls alone.
- Types with few falls improve little, but the experiment gives them only a few more falls each and cannot tell why.

## Design
- Swin, seed 42, labels covered. Nested subsets of 10, 25, 50 and 75% of each type's training falls, at least one fall per type; 100% is the principal run.
- Split 1 has three draws, splits 2 and 3 have one each: 23 points, tested on the unchanged fall-disjoint test sets.
- **One training seed per point,** not the three the brief suggests. Seed variation in the principal benchmark is about one to two points.
- All 32 types are present in every subset.

## Results
Means over the available curves (five per fraction; three at 100%).

| Share of falls | Training falls | Training images | Group, fall-balanced, % | Type, fall-balanced, % | Type, per image, % | Type macro-F1, per meteorite |
|---|---|---|---|---|---|---|
| 10% | 43 | 1,747 | 66.4 | 23.2 | 21.8 | 0.111 |
| 25% | 93 | 2,137 | 73.0 | 38.9 | 34.1 | 0.202 |
| 50% | 181 | 2,898 | 77.2 | 46.1 | 39.6 | 0.267 |
| 75% | 269 | 3,504 | 82.0 | 49.5 | 44.0 | 0.302 |
| 100% | 359 | 4,291 | 85.1 | 51.9 | 45.6 | 0.325 |

- **Type accuracy** (fall-balanced) gains 15.7 points from 10% to 25% of the falls and 2.4 from 75% to 100%. The last step is positive in 4 of 5 curves.
- **At 10%** the draws differ widely (14.7–29.5%).
- **Group accuracy** starts higher and rises less.

**Descriptive fit,** accuracy = a + b · ln(falls), within 43–360 falls: b = 0.125 for type and 0.078 for group accuracy per meteorite. Doubling the falls thus goes with about 9 and 5 points. The fit describes this range only; nothing is extrapolated.

## One large fall in every subset (post hoc)
MIL 03377 is the only training fall of type CO3.05. The rule of at least one fall per type puts its 1,010 images into every subset.

| Share of falls | MIL 03377 among training images, % | Test images answered CO3.05, % | Test images that are CO3.05, % |
|---|---|---|---|
| 10% | 57.9 | 21.0 | 1.9 |
| 25% | 47.3 | 11.0 | 1.9 |
| 50% | 34.9 | 6.9 | 1.9 |
| 75% | 28.8 | 4.9 | 1.9 |
| 100% | 23.5 | 3.4 | 1.9 |

At 10% the model names CO3.05 far too often. As the subsets grow, this fall loses weight and accuracy recovers. That part of the recovery reflects the class mix rather than additional falls. Its size was not measured.

## Rare types
As planned in the protocol, these are the types with fewer than 10 training falls at 100%: 18 of 32.

| Share of falls | Training falls of these types | Recognized, per image, % | Recognized, fall-balanced, % | Other types, per image, % |
|---|---|---|---|---|
| 10% | 18 | 18.2 | 15.9 | 24.1 |
| 25% | 28 | 18.2 | 17.1 | 44.2 |
| 50% | 50 | 19.6 | 18.7 | 52.3 |
| 75% | 69 | 21.5 | 22.1 | 58.3 |
| 100% | 93 | 21.7 | 24.3 | 60.9 |

- Recognition of the rare types rises slightly. Intervals are wide: 13.4–30.3% per image at 100%.
- These types go from one to about 5 training falls each. The experiment does not show what 20 or 50 falls would do.

## What can be said
- **More independent falls go with better recognition** in this collection, with smaller gains at the end of the observed range.
- **Group and type recognition behave differently:** groups are learned from fewer falls.
- **Fine types are probably still limited by data,** since the curve has not flattened, but the last step is small and within the variation between runs.
- **Falls and images grow together** in these subsets, so Fig. 5a and 5b cannot separate them. The equal-budget experiment does (`Independent_Sample_Diversity_Analysis.md`).
- **No intrinsic limit of optical classification** can be inferred.
