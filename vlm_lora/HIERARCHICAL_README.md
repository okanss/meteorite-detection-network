# Hierarchical Multimodal Pipeline (Clean Workspace)

## Folder
`densenet/`

## What You Build
- Stage 1 classifier: broad class (`class1name`)
- Stage 2 classifier: fine class (`classification`)
- Routed inference: Stage 1 output guides Stage 2

## Step-by-Step Walkthrough

1. Prepare splits
```bash
python scripts/prepare_hierarchical_data.py \
  --dataset-json /path/to/antarctic_full_dataset.json \
  --out-dir data/splits
```

2. Build stage datasets
```bash
python scripts/build_stage_datasets.py \
  --splits-dir data/splits \
  --images-dir /path/to/images \
  --out-dir data/processed
```

3. Train Stage 1 (coarse)
```bash
python scripts/train_stage.py \
  --train-json data/processed/train_stage1.json \
  --images-dir /path/to/images \
  --output-dir outputs/stage1 \
  --max-steps 300
```

4. Train Stage 2 (fine)
```bash
python scripts/train_stage.py \
  --train-json data/processed/train_stage2.json \
  --images-dir /path/to/images \
  --output-dir outputs/stage2 \
  --max-steps 300
```

5. Evaluate each stage on validation/test
- Reuse your existing evaluation notebook pattern with each stage's adapter.

6. Implement routed inference
- Fill `scripts/router_inference.py`.
- Compare routed accuracy against single-stage fine model.

## Suggested First Experiment
- Stage 1: `class1name`, label-only target
- Stage 2: `classification`, label-only target
- Same base model for both stages (11B 4bit) for consistency
