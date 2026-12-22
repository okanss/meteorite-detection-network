# Dataset audit, historical exposure and repeated splits (v9, Phase 1)

20 December 2026. Scripts: `Experiments/scripts/v9_01_dataset_audit.py`, `v9_02_exposure_audit.py`, `v9_03_repeated_splits.py`. They only read the v7 files (`v7/Split_Manifest.csv`, `Experiments/audit/`, `duplicates/`) and the metadata snapshot.

## 1. Dataset flow
| Step | Images | Meteorites | Recorded falls |
|---|---|---|---|
| NASA database records (snapshot 10 March 2026) | 23,175 records | | |
| Records with a thin-section ("ts") listing | 2,111 records | | |
| Thin-section listings | 7,560 | | |
| Distinct image files (5 files listed twice) | 7,555 | 2,110 | 1,120 |
| Thin-section images (minus 1 slice photograph) | 7,554 | | |
| Files of the 32 types with ≥ 50 images | 5,899 | 1,591 | 767 |
| Benchmark files in the new splits (5 excluded) | 5,894 | 1,590 | 766 |

Each experimental protocol's exact size (training, validation and test) is in `Dataset_Flow.csv`. The fall-disjoint splits have 4,290 / 827 / 777, 4,291 / 825 / 778 and 4,291 / 824 / 779 images; the image-level split has 4,129 / 885 / 885.

## 2. Data-quality categories that v8 merged
These are different problems and should be described separately:

| Category | Count | What it is | Treatment |
|---|---|---|---|
| Duplicate listings | 5 files (10 listings) | The same file name listed twice. In 3 cases (LAP004840_37 PPL, REF, XN) the second listing is under another meteorite of another type (LAP 03840, LL6, and LAP 04840, R6). In 2 cases (BTN 00300, SAN 03489) it is under the same meteorite. | De-duplicated to 7,555 files. The 3 LAP files are excluded. |
| Byte-identical files | 8 pairs | Different file names, identical bytes, always within one meteorite | Kept. A meteorite never crosses a partition. |
| Near-duplicates, same meteorite | 695 pairs | The same field of view (SIFT + RANSAC), within one meteorite | Kept, for the same reason |
| Near-duplicates, different meteorites | 3 pairs | PRE 95401 (L3.4) and PRE 95411 (R3): each shows the other's field of view, so the files were probably exchanged | The 4 PRE files are excluded |
| Contradictory specimen assignments | 7 images | 3 LAP files + 4 PRE files | Excluded from the new splits |
| Slice photograph | 1 | GRO 06050, listed as "ts" but not a thin section | Excluded |
| Images without one illumination | 17 | 16 NASA photographs of ALH 81005 + the slice photograph | Kept in the counts; not in the 32 types |
| Excluded images, all types | 8 | Slice photograph + 7 contradictory assignments | |
| Excluded images, 32 types | 5 | 3 LAP (LL6) + 2 PRE 95401 (L3.4) | 5,899 → 5,894 benchmark files |

**Terminology fix for v9:**
- The database lists 7,560 thin-section image entries. These are 7,555 distinct files, one of which is a slice photograph, so there are 7,554 thin-section images.
- v8's illumination counts (2,869 XPL, 2,763 PPL, 1,911 RL) are over the 7,560 listings. Over distinct files they are 2,868, 2,760 and 1,910, plus 17 files without an illumination.

## 3. Recorded falls
`Recorded_Fall_Manifest.csv` has one row per recorded fall (catalog-defined pairing group): its members, images, types and its share of each type's images.
- **Definition:** a recorded fall is a connected component of the PAIR and PAIRING links over all 23,175 records, or a single unpaired stone. It is an operational approximation of physical fall identity, and incomplete pairing records may leave some physically related stones in different groups.
- **Counts:**
  - all files: 1,120 recorded falls;
  - the benchmark: 767 (766 after the exclusions), of which 142 have more than one meteorite;
  - 10 recorded falls contain more than one fine type.

## 4. Historical exposure (`Historical_Fall_Exposure_Audit.csv`)
For each recorded fall the file lists:
- its role in every split protocol (image-level, meteorite-disjoint 1–3, fall-disjoint 1–3);
- the analysis steps that used it: checkpoint selection, the v7 balanced-setup selection, model-averaging weights, the Swin–VLM rule, temperatures and thresholds, the v8 adaptation choices, SHAP and error analysis.

| Benchmark falls (766) | Number |
|---|---|
| Used in training somewhere | 764 |
| In a validation set somewhere | 679 |
| In a test set somewhere | 675 |
| Used for evaluation or selection (validation or test) | 756 |
| Used in the v7 balanced-setup selection (validation falls of all three splits) | 406 |
| In the SHAP analysis | 93 |
| **Untouched (never used)** | **0** |

The 194 benchmark falls that were only ever training falls in the fall-disjoint splits are the largest ones (3,709 images of any type, 3,674 of the 32 types). 184 of them were nevertheless evaluated in the image-level or meteorite-disjoint splits.

**Conclusion:**
- No recorded fall of the benchmark is untouched, so a genuinely independent holdout cannot be built from these data.
- Any new split of them (such as the planned grouped 5-fold cross-validation) is an internal robustness analysis and must not be described as independent confirmation.

## 5. Repeated observations across the three fall-disjoint test sets (`Repeated_Split_Analysis.csv`)
| Unit | Pooled predictions | Unique | Tested once | Twice | Three times | Pooled predictions on repeated units |
|---|---|---|---|---|---|---|
| Image | 2,334 | 1,477 | 846 | 405 | 226 | 64% |
| Meteorite | 678 | 442 | 262 | 124 | 56 | 61% |
| Recorded fall | 593 | 397 | 241 | 116 | 40 | 59% |

- **Overlap between splits:** about 46% of the test images of one split are test images of another split, and 24–29% are validation images of another split (`Repeated_Split_Overlap.csv`).
- **Consequence for v9:** three-split results are means of three dependent estimates, not three independent replications. Their intervals already use one resample of falls for all three splits, so a fall that recurs is resampled together. The manuscript should give the numbers of unique images, meteorites and falls beside every three-split mean.
