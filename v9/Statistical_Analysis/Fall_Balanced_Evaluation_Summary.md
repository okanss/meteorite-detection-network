# Fall-balanced evaluation (v9 brief, item 3)

20 December 2026. Script: `Experiments/scripts/Fall_Balanced_Evaluation.py`; checks in `test_fall_balanced.py`. No model was retrained: the analysis uses the saved test predictions of v7 and v8.

## What was computed
- **Three units of evaluation:**
  - image (every image weight 1);
  - meteorite (one answer per meteorite, weight 1);
  - fall-balanced meteorite: each meteorite has weight 1/n_f, where n_f is the number of test meteorites of its recorded fall in that split, so every held-out fall counts once.
- **Fall balancing differs from class balancing:** fall balancing weights falls; the macro averages weight classes. Both are reported.
- **Metrics,** for broad groups and types:
  - accuracy, macro-F1, macro-precision, macro-recall (= balanced accuracy);
  - per-class recall, precision and F1 (`Fall_Balanced_Per_Class.csv`);
  - weighted confusion matrices (`Fall_Balanced_Confusion_Matrices.csv`).
- **Intervals:** 95%, 10,000 bootstrap resamples of whole falls, exactly as in v7. With every weight set to 1, the code reproduces the v7 tables, intervals included (88 rows checked by assertion).
- **Models:**
  - single-split models (split 1): generative VLM, constrained VLM, fine-tuned VLM features;
  - three-split models (mean of the three splits): DenseNet121, Swin patches, Swin whole image, balanced Swin, original VLM features, original VLM features + Swin, fine-tuned VLM features + Swin.
- **Metric checks** (all passed):
  - with one meteorite per fall, the fall-balanced values equal the meteorite values;
  - the weighted confusion counts sum to the number of falls;
  - a hand-made example matches.

## Type accuracy, the three units (mean of three splits unless "split 1")
| Model | Image | Meteorite | Fall-balanced |
|---|---|---|---|
| DenseNet121 | 41.7% | 47.8% | 47.9% |
| Swin, patches | 44.9% | 51.3% | 51.0% |
| Swin, whole image | 46.2% | 51.2% | 51.9% |
| Swin, balanced | 40.7% | 51.3% | 51.9% |
| VLM, free answer (split 1) | 42.9% | 48.5% | 47.8% |
| VLM, 32 types (split 1) | 45.9% | 54.1% | 54.1% |
| VLM features, original model | 37.2% | 48.4% | 49.1% |
| VLM features + Swin, original model | 47.5% | 53.8% | 54.9% |
| VLM features + Swin, fine-tuned model | 46.2% | 55.1% | 56.1% |

Broad groups, Swin whole image: 83.2% per image, 86.7% per meteorite, 85.6% fall-balanced (95% interval 82.0–88.9). All other values are in `Fall_Balanced_Results.csv`.

## Do the conclusions change when large falls no longer dominate?
**No.**
- **Size of the change:** the fall-balanced estimates are within about 1.5 points of the meteorite-level ones.
- **Statistical significance:** across all comparisons of v7 (families A, B, I) and v8 (family K with the three-split mean, and the exploratory original-model hybrid), recomputed at each unit, no comparison changes whether it is significant after Holm correction between the meteorite and fall-balanced units.
- **What stays significant:**
  - balanced vs whole-image Swin: higher type macro-F1 (+0.072 fall-balanced) and lower accuracy per image;
  - the constrained VLM vs its free answers: higher accuracy;
  - the original-model VLM features vs Swin: lower accuracy per image.
- **The v8 combination vs Swin:**
  - fall-balanced, three-split mean: +4.2 points per meteorite (95% CI 0.6 to 7.8, unadjusted P = 0.025);
  - after Holm correction within family K as defined in v8: P = 0.15;
  - split 3: +1.2 points (−4.4 to 7.1).

## Note on the comparison families
- **What happened:** in the first run of this script, family K held only the three-split mean (2 comparisons per unit and metric). That made the v8 combination look significant (Holm P = 0.045–0.049).
- **The fix:** this was a mistake in the family definition, not a result. Family K was set back to v8's definition: split 2, split 3 and the three-split mean, type and group, 6 comparisons per unit and metric. That is the definition reported here and in v8.
- **For the text:** any statement on the v8 combination must use v8's family, as here.
