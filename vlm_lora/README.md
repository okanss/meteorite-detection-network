# Llama-3.2-11B-Vision LoRA baseline (Unsloth)

Parameter-efficient VLM baseline: image + instruction → label-only answer, 4-bit base model with LoRA adapters.

- `notebooks/Antarctic_Meteorite_Unsloth_Vision_Finetune.ipynb` — fine-tuning (coarse `class1` or fine labels, resumable)
- `notebooks/Antarctic_Model_Evaluation.ipynb` — evaluation of trained adapters (accuracy, macro / weighted F1, per class)
- `notebooks/Hierarchical_Multimodal_End_to_End.ipynb` — two-stage (coarse → fine) pipeline
- `scripts/` — command-line version of the same flow: `prepare_hierarchical_data.py`, `build_stage_datasets.py`,
  `train_stage.py` (calls `train_unsloth_vision.py`), `router_inference.py`
- `HIERARCHICAL_README.md`, `PLAN.md` — step-by-step walkthrough and design notes

```bash
pip install -r requirements.txt
python scripts/prepare_hierarchical_data.py --dataset-json ../data/antarctic_ts_dataset.json.gz --out-dir data/splits
```

A GPU with enough memory for an 11B 4-bit model is required for training (Colab A100 or comparable).
