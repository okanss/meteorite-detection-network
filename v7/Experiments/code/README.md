# Reruns for Paper v4: DenseNet baseline, Swin ablations, VLM single-stage

This folder holds one setup for the runs the revised paper still needs:

1. **DenseNet121 baseline on the Swin split.** v4's DenseNet numbers came from a run on 141 rare types the Swin model never sees.
2. **Swin ablations:**
   - epochs;
   - class filter;
   - patch-based vs single-image inference;
   - a speed measurement for the "milliseconds per image" sentence.
3. **VLM single-stage fine-type run.** It has a recorded epoch count, exact-label scoring and saved raw answers.

It also checks the reported Swin checkpoint against its saved results (job A), and settles how the VLM coarse-only 89.4 % was scored (job E3).

Everything writes its settings, split-file checksum, package versions, GPU and run times to `manifest.json`, so the Methods text can be written from the files.

## Contents

| Path | What it does |
|---|---|
| `common.py` | Shared code: split rebuilding, image lookup, metrics, manifests |
| `make_splits.py` | Writes and checks `splits/*.csv` (already generated; re-running reproduces them) |
| `splits/swin_min50.csv` | The reported Swin split: 4,129 / 885 / 885 images, 32 types, 5 groups |
| `splits/swin_min100.csv` | Same split, types with ≥ 100 images only: 3,555 / 764 / 762, 20 types |
| `splits/swin_all.csv` | All 173 types: 5,289 / 1,133 / 1,133; its test set **contains the 885** |
| `splits/densenet_rare.csv` | The rare-class split behind v4's current DenseNet numbers: 1,160 / 248 / 248 (for reference) |
| `splits/vlm_8020.csv` | The original single-stage VLM split: 6,048 / 1,512 (seed 3407) |
| `densenet/train_densenet.py` | DenseNet121; `--recipe flat` (v4 Methods) or `--recipe dualhead` (the rare-class run's recipe) |
| `swin/run_swin.py` | Patch-Swin training and evaluation, copied from `patch_swin_pipeline.ipynb` |
| `vlm/vlm_single_stage.py` | VLM `train`, `eval` (saves raw answers, exact labels) and `rescore` (CPU) |
| `summarize.py` | One table across runs, optionally on a shared set of test images |
| `Reruns_Colab.ipynb` | All jobs as Colab cells |
| `requirements.txt` | Packages beyond Colab's defaults |

## How the splits nest

```
swin_all (173 types)   test 1,133 = 885 (min50) + 248 (rare)
 └─ swin_min50 (32)    test 885   ← the reported Swin test set (authors confirmed all 885 IDs)
     └─ swin_min100 (20) test 762 ← subset of the 885
```

Because the test sets nest, `summarize.py --restrict` can score runs with different filters on the same images:
- the unfiltered model on the 885;
- the ≥ 50 and ≥ 100 models on the 762.

The Swin splits are rebuilt from the metadata with the notebook's own logic; no images are needed. `make_splits.py --check-swin-predictions image_level_predictions.csv` confirms the 885 test IDs against the saved 15 April predictions.

## What is identical to the original notebooks, and what is not

**Identical:**
- **Swin:** patching (224 / 112, cap 32, bottom-right window, black padding), the 10 % random-window swap and the augmentations.
- **Swin model and training:** the dual heads (0.3 / 0.7), AdamW (backbone 1e-5, heads 1e-4, wd 0.01), the warm-up of min(500, 10 %) steps plus cosine, label smoothing 0.1, clipping 1.0 and batch 32.
- **Swin selection and scoring:** the checkpoint is chosen on validation fine accuracy per patch; mean and confidence pooling; the same output files (`evaluation_metrics.csv`, `image_level_predictions.csv`, `patch_level_predictions.csv`).
- **DenseNet:** the `flat` recipe copies `Antarctic_DenseNet121_Colab.ipynb` (lr 1e-3, wd 1e-4, 10° rotation, jitter 0.15, cosine per epoch, 64 epochs, seed 42, unweighted cross-entropy).
- **VLM:** the LoRA settings (r 32, α 16, vision + language, attention + MLP), the optimiser, the prompt and the decoding (temperature 0.05, min-p 0.1, ≤ 32 tokens).

**Different, on purpose:**
- Every run uses a **fixed split file**, and DenseNet now has a **separate validation set**: the best epoch is chosen on val and scored once on test.
- Runs are **seeded** (42; 3407 for the VLM). The Swin notebook seeded only the split.
- Each run uses **one uninterrupted schedule**: no session restarts. A VLM run interrupted by Colab resumes the same schedule with `--resume`.
- **VLM scoring uses exact labels.** The old truncated score is reported next to it, and the raw answers are saved.
- `--num-workers` and `--cache-images` only change speed. The pixels and the method stay the same.

**Note for the paper.** The reported Swin model (epoch 9) was trained across Colab sessions with restarts. The ablation runs are fresh single-schedule runs, so their 9-epoch run (C2) will not reproduce 95.6 % / 78.0 % exactly. The ablation section should compare the ablation runs with C2, not with the headline numbers.

## Before you start on Colab

Make one working folder in your Google Drive (the notebook's default is `MyDrive/meteorite_reruns`) and put these in it:

| File | Needed for | Source |
|---|---|---|
| `antarctic_meteorite_images.zip`, the thin-section JPEGs | every job | the authors' Drive (`Antarctic_Meteorites/Data/`). The images are not on GitHub. |
| `best_model.pth`, the reported Swin checkpoint (epoch 9) | A1, A2 | the authors' computer |
| `vlm_coarse_adapter/`, the original coarse-only adapter folder (`ant_lora_<date>_<time>`, renamed) | E3 | the authors' Drive (`Antarctic_Meteorites/Models/`) |
| `image_level_predictions.csv` from 15 April (optional) | split check | the authors' computer |

**Other ways in:**
- **Images already unzipped:** if the images sit in a Drive folder, set `IMAGES_FOLDER` in cell 1 instead of uploading a zip.
- **A folder shared with you:** add a shortcut to it in My Drive, then point the cell 1 paths at it.

**What the notebook gets elsewhere:** the code, metadata and split files come from GitHub. Cell 4 lists which inputs are present, and jobs without their inputs are skipped.

## Run order (the Colab notebook follows it)

The commands below use `IMAGES=/content/images` (cell 3 copies the JPEGs there), `RUNS=<working folder>/reruns_out` and `CKPT=<working folder>/best_model.pth`.

| Job | Command (from this folder) | GPU time (rough) | Feeds |
|---|---|---|---|
| A1 Confirm reported checkpoint | `python3 swin/run_swin.py --eval-only --checkpoint $CKPT --images-dir $IMAGES --out-dir $RUNS/A1_swin_confirm --time-images 200` | minutes (fine on a 4 GB laptop GPU) | headline numbers, Table 4, weighted-F1, ms/image |
| A2 Single-image ablation | `python3 swin/run_swin.py --eval-only --checkpoint $CKPT --input resize --images-dir $IMAGES --out-dir $RUNS/A2_swin_resize --time-images 200` | minutes | "Patch-based vs single-image" |
| B1 DenseNet fine | `python3 densenet/train_densenet.py --task fine --images-dir $IMAGES --out-dir $RUNS/B1_densenet_fine` | ≈ 30 min | Tables 2–3, D1 |
| B2 DenseNet coarse | `python3 densenet/train_densenet.py --task coarse --images-dir $IMAGES --out-dir $RUNS/B2_densenet_coarse` | ≈ 30 min | Table 2, D1 |
| C1–C3 Epoch ablation | `python3 swin/run_swin.py --epochs N --images-dir $IMAGES --out-dir $RUNS/C_swin_eNN` for N = 3, 9, 30 | 42 Swin epochs | "Epoch count" |
| D1 ≥ 100 filter | `python3 swin/run_swin.py --split-csv splits/swin_min100.csv --epochs 9 --images-dir $IMAGES --out-dir $RUNS/D1_swin_min100` | ≈ 8 Swin epochs | "Class filter threshold" |
| D2 No filter | `python3 swin/run_swin.py --split-csv splits/swin_all.csv --epochs 9 --images-dir $IMAGES --out-dir $RUNS/D2_swin_all` | ≈ 12 Swin epochs | "Class filter threshold" |
| E1 VLM fine train | `python3 vlm/vlm_single_stage.py train --level fine --epochs 10 --images-dir $IMAGES --out-dir $RUNS/E1_vlm_fine` | ≈ 4.5 h (from the coarse run's 94 min for 3 epochs on 6,048 images) | Table 3, D3 |
| E2 VLM fine eval | `python3 vlm/vlm_single_stage.py eval --level fine --adapter $RUNS/E1_vlm_fine/adapter --images-dir $IMAGES --out-dir $RUNS/E1_vlm_fine` | ≈ 30–60 min | Table 3, D3 |
| E3 Original coarse adapter | `python3 vlm/vlm_single_stage.py eval --level coarse --split-csv splits/vlm_8020.csv --adapter <working folder>/vlm_coarse_adapter --images-dir $IMAGES --out-dir $RUNS/E3_vlm_coarse_original` | ≈ 1 h | D4 (89.4 % on 100 or 1,512 images?) |

**Swin epoch time.**
- **What sets it:** data loading. Each patch opens its full image, as in the notebook.
- **How to estimate the total:** the first epoch prints its duration; multiply by the number of epochs.
- **To make it faster:** pass `--cache-images` when the runtime has enough RAM (about 2 MB per image, so ≈ 12 GB for `swin_min50`, ≈ 16 GB for `swin_all`), and keep `--num-workers` at 8.

**Optional extras:**
- **Seed variance:** repeat C2 with `--seed 1` and `--seed 2`. This gives a seed-to-seed spread, which the Results text currently says is missing.
- **Original fine adapter:** if the original fine single-stage adapter is still on Drive, run E2 on it too (`--split-csv splits/vlm_8020.csv`). That re-scores the reported 80.4 % run with exact labels, but it still won't recover its epoch count.

**Then summarise:**

```bash
python3 summarize.py $RUNS/* --out $RUNS/summary_all.csv
python3 summarize.py $RUNS/A1_swin_confirm $RUNS/C_swin_e09 $RUNS/D2_swin_all $RUNS/B1_densenet_fine $RUNS/E1_vlm_fine --restrict splits/swin_min50.csv --out $RUNS/summary_on_885.csv
python3 summarize.py $RUNS/C_swin_e09 $RUNS/D1_swin_min100 --restrict splits/swin_min100.csv --out $RUNS/summary_on_762.csv
```

## What to send back

The `RUNS` folder **without** the large files (`*.pth`, `adapter/`, `trainer/`):

```bash
cd $RUNS/.. && zip -r reruns_results.zip $(basename $RUNS) -x '*.pth' '*/adapter/*' '*/trainer/*'
```

Each run folder holds:
- `manifest.json` (settings, versions, GPU, timings);
- `metrics.json`;
- `test_predictions.csv`;
- the per-class tables.

Swin runs also hold the notebook-format CSVs, and VLM runs hold `answers.csv` with the model's raw answers.

## Tested so far

- **What ran:** on CPU, every script ran end to end with 30 synthetic images and untrained weights (`--no-pretrained`, `--limit-per-split`). That covers both DenseNet recipes, Swin training, evaluation-only, single-image mode, timing, the image cache, the summary table and VLM re-scoring.
- **What hasn't run:** nothing has run on the real images. VLM `train` and `eval` need a CUDA GPU with Unsloth and have not been executed. Their training and generation calls are copied from the original notebooks.
- **The split files:** they match every count the authors reported (4,129 / 885 / 885; 248; 1,512).
