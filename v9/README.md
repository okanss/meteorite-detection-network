# v9 revision: fall-independent evaluation, artifact control and learning curves

This folder holds the code, protocol, data splits, label masks, predictions and result tables of v9 (December 2026). v9 asks how much related samples, printed labels and image encoding change the apparent accuracy of meteorite classification from thin-section images, and what the models achieve on recorded falls they have never seen.

A **recorded fall** is a pairing group of NASA's catalog, or a single unpaired stone. It is not an observed fall: Antarctic meteorites are finds.

v9 builds on [`../v7/`](../v7/) and [`../v8/`](../v8/). The scripts read the earlier predictions, splits and masks from there.

**Not included:**
- the thin-section images (available from NASA's Antarctic Meteorite Classification Database, https://curator.jsc.nasa.gov/antmet/);
- model weights;
- the manuscript files, including the scripts that contain its text;
- review sheets of the mask audit, because they show the images;
- the material for the expert assessment of the attribution maps, because the assessment is blinded and has not been done yet.

## Status of the evidence
- **No independent holdout.** Every recorded fall of the benchmark had been used in earlier versions (`Dataset_Audit/Historical_Fall_Exposure_Audit.csv`). The 13 meteorites that were classified later are a descriptive check only.
- **The mask audit was made by an AI tool** (Claude), not by a person. No human has checked the revised masks yet. About 3% of the images may still show a meteorite number, an estimate from 12 images.
- **One collection.** Nothing here tests other meteorite collections.

## Protocol and reports
| File | Content |
|---|---|
| `V9_Protocol.md` | The rules, frozen on 20 December 2026 before the first v9 GPU job (lines 1–100; checksum in `V9_Protocol.sha256`). Corrections and post hoc analyses are listed below line 100. Folder names in this file are the original local ones. |
| `Statistical_Analysis/V9_Results_Report.md` | Principal benchmark, split type, labels, exposure, cross-validation, DINOv2, selective classification |
| `Learning_Curves/*.md` | Learning curves; more falls against more images |
| `Dataset_Audit/Dataset_Audit_Report.md` | Counts, duplicates, exclusions, historical exposure |
| `Annotation_Validation/Annotation_Masking_Validation_Report.md` | AI audit of the label masks and the revision |
| `Independent_Evaluation/Independent_Evaluation_Report.md` | Why there is no holdout; the 13 later meteorites |

## Folders
| Folder | Content |
|---|---|
| `Experiments/code_v9/`, `Experiments/scripts_v9/` | Code of the GPU jobs and their queue. Swin training uses `../v7/Experiments/code/swin/run_swin.py`. |
| `Experiments/colab/` | `V9_Colab.ipynb` (the notebook that ran the jobs) and the scripts that build it and its code bundle |
| `Experiments/splits_v9/` | Splits for controlled exposure, cross-validation, learning curves and equal image budgets |
| `Experiments/results_20261221_1949/runs/` | Predictions, scores, settings, metrics and logs of every GPU job |
| `Experiments/scripts/` | Audits, statistics and tables (CPU) |
| `Annotation_Validation/Corrected_Annotation_Masks/` | Revised label masks of all 7,555 images (255 = covered) and of the 33 later images |
| `Statistical_Analysis/`, `Learning_Curves/`, `Dataset_Audit/`, `Independent_Evaluation/` | Result tables and reports |
| `Prediction_Files/` | Index of all saved prediction files of v7, v8 and v9 with SHA-256, and the test predictions of the 74 Swin runs in one table |
| `Figures/src/` | Figure scripts |
| `manuscript/v9_numbers.py` | Reads the result files; used by some scripts. The manuscript itself is not here. |

## GPU jobs
- **77 training runs:** 18 principal (Swin and balanced Swin, three splits, three seeds), 11 for split type and labels, 9 for controlled exposure, 10 for cross-validation, 20 for learning curves, 6 for equal image budgets, 3 DINOv2 classifiers. In addition: 6 scoring runs on the later meteorites and one timing run.
- **Hardware and software:** NVIDIA A100 on Google Colab; torch 2.10.0, timm 1.0.31, transformers 4.56.2, unsloth 2026.3.15.
- **Interrupted runs:** `B3_C2_seed42` and `B5_lc_s1_d1_f010` were continued from their saved state after Colab lost its connection. All 74 Swin runs have 20 complete epochs.
- **Not retrained:** the vision–language models and their combination with Swin. Their results come from the saved v7 and v8 predictions, which use the earlier masks.

## Reproducing the tables (CPU)
Run from `v9/`:
```bash
R=Experiments/results_20261221_1949/runs
python3 Experiments/scripts/Fall_Balanced_Evaluation.py
python3 Experiments/scripts/v9_02_exposure_audit.py
python3 Experiments/scripts/v9_03_repeated_splits.py
python3 Experiments/scripts/v9_04_statistics.py
python3 Experiments/scripts/v9_05_selective.py
python3 Experiments/scripts/v9_08_splits.py
python3 Experiments/scripts/v9_10_analysis.py --runs $R
python3 Experiments/scripts/v9_11_followup.py --runs $R
python3 Experiments/scripts/v9_13_manuscript_extras.py
python3 Experiments/scripts/v9_14_prediction_index.py
```
Before the upload, these scripts were run in this folder layout. They reproduced the committed tables: all files were identical, except that `v9_Statistical_Comparisons.csv` had the same values in another layout.

The figure scripts are run from `Figures/src/`, for example `python3 fig3.py`. `figS.py` copies two figures that the v7 scripts must draw first.

Python 3.12.2, NumPy 2.4.1, pandas 3.0.0, scikit-learn 1.8.0, SciPy 1.17.0.

`v9_01_dataset_audit.py` also needs the metadata snapshot, and `v9_05_mask_audit_sample.py`, `v9_06_mask_corrections.py`, `v9_07_mask_only.py` and `build_bundle_v9.py` need the images or the snapshot. Neither is stored here under the path that these scripts expect.
