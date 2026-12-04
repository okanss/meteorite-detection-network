# Patch-based Swin pipeline

Patch-based Antarctic meteorite classification with a Swin Transformer backbone (`timm`, falling back to `torchvision`).

## What the pipeline does

- Reads the metadata schema (`samples`, `class1name`, `classification`, `images`; plain or `.gz` JSON)
- Keeps thin-section images only (`image_category == "ts"`)
- Extracts overlapping 224×224 patches with stride 112 and caps the number of patches per image
- Trains a Swin classifier on patches with a shared backbone and a fine head plus an optional coarse head
- Aggregates patch logits to image-level predictions (mean and confidence-weighted pooling)
- Writes CSV results and a run manifest
- Splits by sample ID (80 / 10 / 10, per fine class) so patches of one specimen never cross splits

## Usage

```bash
pip install -r requirements.txt
export HMP_IMAGES_DIR=/path/to/images
python run_patch_swin.py
```

Outputs go to `patch_swin/outputs/<timestamp>/` (or `HMP_OUTPUT_DIR`):
`patch_level_predictions.csv`, `image_level_predictions.csv`, `evaluation_metrics.csv`, `run_manifest.json`, `best_model.pt`, `last_model.pt`.

## Environment variables

`HMP_DATASET_JSON`, `HMP_IMAGES_DIR`, `HMP_IMAGES_ZIP` (auto-extracted if the image folder is missing), `HMP_DRIVE_FOLDER` (Colab),
`HMP_OUTPUT_DIR`, `HMP_PATCH_SIZE` (224), `HMP_PATCH_STRIDE` (112), `HMP_MAX_PATCHES` (256), `HMP_TRAIN_PATCH_SAMPLING` (random),
`HMP_EVAL_PATCH_SAMPLING` (full), `HMP_EPOCHS` (5), `HMP_BATCH_SIZE` (8), `HMP_LR` (1e-4), `HMP_WEIGHT_DECAY` (1e-2),
`HMP_NUM_WORKERS` (0), `HMP_MODEL_NAME` (`swin_tiny_patch4_window7_224`), `HMP_PRETRAINED` (1), `HMP_USE_DUAL_HEAD` (1),
`HMP_COARSE_LOSS_WEIGHT` (0.5), `HMP_SEED` (42). The values in parentheses are the code defaults.

## Notebooks (`notebooks/`)

- `patch_swin_pipeline.ipynb` — the 32-class (≥ 50 images per class) training notebook: 70/15/15 split, dual head, warm-up cosine LR, label smoothing 0.1, mean / confidence aggregation. Images must already be on disk (`HMP_IMAGES_DIR` or `HMP_IMAGES_ZIP`)
- `Patch_Swin_Colab_Upload.ipynb` — Colab runner around the package
- `low_samples_training.ipynb` — experiments with rare classes (Swin-patch or DenseNet121 mode)
- `SHAP_Saliency.ipynb` — saliency exploration (run from `patch_swin/notebooks`)
