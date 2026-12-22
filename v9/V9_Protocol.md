# v9 protocol: artifact-controlled benchmark, controlled exposure, learning curves and a foundation-model baseline

Written on 20 December 2026, before any v9 GPU result exists. Phase 1 (re-analysis of the saved v7/v8 predictions) is finished and is not covered here. Nothing in this file is changed after results are seen; corrections are added at the end with a date and a reason. Its SHA-256 is recorded in `V9_Protocol.sha256` before the first GPU job runs.

## Questions
1. Do the principal results of v7 hold on a corrected, consistently encoded benchmark, and how much do they vary with the training seed?
2. How large are the effects of the split type (image-level, meteorite-disjoint, fall-disjoint) and of covering the labels, when both are compared with identical preprocessing?
3. On one common test set, how much does training on other images of the same meteorite, or on other meteorites of the same recorded fall, raise accuracy compared with training on neither?
4. How does accuracy change with the number of independent training falls, and do more falls help more than more images of the same falls?
5. Does a general-purpose self-supervised visual encoder (DINOv2) perform differently from the whole-image Swin model?

## Fixed for every experiment
- **Data:** the 5,894 benchmark images of the 32 types (`Revision_v7/Experiments/splits/pairing_min50_seed*.csv`); recorded fall = catalog-defined pairing group (`group_id`).
- **Images:** two versions, built in the same way from the original files (OpenCV decode, JPEG quality 95, 4:4:4 chroma, same file names):
  - `orig444`: the original image re-encoded;
  - `mask444`: the printed labels covered with the corrected v9 masks (`Annotation_Validation/Corrected_Annotation_Masks/masks/`), filled with the median colour of the rest of the image. No inpainting.
- **Model:** whole-image Swin-Tiny exactly as v7 (`code/swin/run_swin.py --input resize --epochs 20 --batch-size 32 --lr 1e-4 --weight-decay 0.01 --alpha 0.3 --amp --cache-images`).
  - The epoch with the highest type accuracy on the validation images is used. The test images are scored once, after that choice.
  - Balanced training (`--balance-type 0 --balance-fall 0`), as v7's balanced Swin, is called "balanced Swin".
  - Training seeds are 42, 43 and 44; 42 is v7's.
- **Readout:**
  - one answer per meteorite: the class with the highest mean probability over its images;
  - broad group: from the group head.
- **Metrics:** type and broad-group accuracy and macro-F1 at three units: image, meteorite, and fall-balanced meteorite (weight 1/n_f, `Fall_Balanced_Evaluation.py`).
- **Intervals and comparisons:**
  - 95% intervals: 10,000 bootstrap resamples of recorded falls; one resample for all splits of a mean.
  - Paired comparisons: the same resamples, plus a fall-level permutation test.
  - Holm correction within each family below, per unit and metric. Unadjusted intervals and P values are reported beside the adjusted ones.
- **Reporting:**
  - Every result is reported, including those that do not support a hypothesis.
  - A non-significant difference is not described as equality.

## Blocks
**B1. Principal benchmark** (`mask444`): Swin and balanced Swin × fall-disjoint splits 1–3 × seeds 42/43/44 (18 runs).
- Reported per split, as the mean over seeds, and as the mean over splits.
- Training-seed variability: the standard deviation over seeds within a split, beside the spread over splits.
- Family S: balanced − Swin (three-split mean of seed means), type and group.

**B2. Matched preprocessing (E1–E6)**: Swin, seed 42, `orig444` and `mask444`, on:
- the image-level split (`swin_min50.csv`, v6 Protocol A);
- meteorite-disjoint splits 1–3;
- fall-disjoint splits 1–3.

The fall-disjoint `mask444` runs are those of B1. Family M:
- for each split type: masked − visible;
- for each annotation condition: image-level − fall-disjoint, meteorite-disjoint − fall-disjoint, image-level − meteorite-disjoint.

These compare different test sets, so they are described as associations of the split type, not as causal effects.

**B3. Controlled exposure** (`mask444`, Swin, seeds 42/43/44; `splits_v9/exposure_C{1,2,3}.csv`, built by `v9_08_splits.py`).
- **Common data across conditions:** one common test set (169 images, 116 meteorites, 118 recorded falls) and one common validation set (the validation falls of split 1).
- **Training sets:** matched exactly in size and type mix (1,757 images, 31 types).
  - C1 includes other images of each test meteorite;
  - C2 other meteorites of its fall but not the meteorite;
  - C3 neither.
- **Family E:** C1 − C3, C2 − C3, C1 − C2 (mean over seeds, paired on the test set), type and group.

**B4. Grouped 5-fold cross-validation over recorded falls** (`mask444`, Swin and balanced Swin, seed 42; `splits_v9/cv5_fold*.csv`).
- Every fall is tested exactly once.
- Results are pooled over the five folds and reported as an internal robustness analysis. It is not independent confirmation: every fall has been examined in earlier work.

**B5. Learning curves** (`mask444`, Swin, seed 42; `splits_v9/lc_*.csv`).
- Nested subsets of 10, 25, 50 and 75% of each type's training falls (at least one fall per type) on splits 1–3: three draws on split 1, one on splits 2 and 3. 100% is the B1 seed-42 run.
- Reported against the number of training falls and of training images: type and group accuracy, macro-F1, fall-balanced accuracy, and recall of the types with fewer than 10 training falls.
- A curve of the form a + b·log(falls) is fitted only to describe the observed range; no extrapolation.

**B6. Sample diversity** (`mask444`, Swin, seed 42; `splits_v9/div_*.csv`, split 1, three draws).
- Exactly the same number of training images and type mix in both arms: A = fewer falls with all their images; B = the same images budget spread over as many falls as possible.
- Family D: B − A (mean over draws, paired on the split-1 test set), type and group.

**B7. DINOv2 baseline** (`facebook/dinov2-base`, Apache-2.0; frozen; `mask444`).
- **Features:** the whole image resized to 224 × 224 (as Swin), ImageNet normalization; the CLS token and the mean of the patch tokens, concatenated.
- **Heads, per fall-disjoint split:**
  - multinomial logistic regression with L2 penalties C ∈ {0.01, 0.1, 1, 10};
  - a one-hidden-layer MLP (512 units, dropout 0.2, AdamW, 100 epochs, weight decay ∈ {1e-4, 1e-2}).
- **Choice:** the head and setting with the highest type accuracy on the validation images (as Swin's epoch choice); then the test images are scored once.
- **Broad group:** from the summed type probabilities.
- **Family F:** DINOv2 − Swin (B1 seed 42, three-split mean), type and group.

**B8. Timing** (same A100, 200 test images of split 1, batch 1, 5 warm-up images, synchronized timing).
- **End to end:** reading the file, preprocessing and model, for Swin and for the v8 combination (VLM features of the fine-tuned VLM + probe + Swin + averaging).
- **Also:** throughput at batch 32 (Swin), parameters, and peak memory.
- **Different GPU type:** if the Colab GPU differs from the v7 A100 80 GB, this is stated and only the B8 numbers are compared with each other.

**B9. Meteorites classified after March 2026** (`Independent_Evaluation/new_records_images/`, 33 images of 13 meteorites).
- **Preparation:** masked with the corrected procedure and encoded as `mask444`.
- **Scoring:** once, by the three B1 seed-42 Swin and balanced Swin models (one per split), reported per model and as their mean.
- **Results:**
  - broad-group answers for 13 meteorites (DOM 19208 and DOM 23159 treated as one recorded fall);
  - type answers for the 4 meteorites of the 32 types.
- **Scope:** descriptive only. No interval-based claim, no comparison between models, and not described as independent confirmation.

## Order
1. Corrected masks finished.
2. This file is hashed.
3. The bundle is built with checksums.
4. A smoke phase on 8 images per split runs every code path.
5. Then B1–B9.

Test predictions are analysed only after all runs of a block have finished.

---

# Corrections after freezing

Lines 1–100 above are unchanged (SHA-256 in `V9_Protocol.sha256`). Everything below was added on 22 December 2026, after the results of the GPU batch had been seen.

1. **B3, number of test falls.** The text says 118 recorded falls. The correct number is **116**: 118 was counted before four images were dropped because no training condition had their type. The images (169) and meteorites (116) were counted after that step and are right. No split file and no result changes.
2. **B3, what C2 contains.** The text says C2 includes other meteorites of each test meteorite's fall. This holds for **81 of the 116** test falls. For the other 35, the image budget of their type was already filled by siblings of other test falls, so C2 contains nothing of their fall. In C1, 115 of 116 test meteorites have own images in training, and 69 falls also have a sibling. The planned comparisons are reported as planned, on all 116 falls; the comparison on the 81 falls is reported beside them as post hoc.
3. **Permutation test.** The planned fall-level permutation test was missing from `v9_10_analysis.py`. It was added with `v9_11_followup.py` for all paired comparisons, without changing any earlier number.
4. **Comparisons of different test sets (family M).** `v9_10_analysis.py` resampled the falls of the two test sets separately although they share falls. `v9_11_followup.py` adds intervals and P values from one resample of all falls.
5. **Post hoc analyses.** All files named `v9_posthoc_*` were designed after the results were seen (size of the recorded fall, the fall MIL 03377, exposure on 81 falls, composition of the learning-curve subsets). They are descriptive and are labelled as such wherever they are used.
