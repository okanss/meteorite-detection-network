# Hierarchical Multimodal Pipeline Plan

## Objective
Build a two-stage multimodal classification system for Antarctic meteorite thin sections:
- Stage 1 (coarse): predict `class1name` (7 broad classes)
- Stage 2 (fine): predict `classification` (fine-grained label)

Final prediction is produced by multimodal models, aligned with your teacher's guidance.

## Why This Architecture
- Coarse-first routing reduces confusion among many fine labels.
- Stage 2 can specialize per coarse class or run globally with coarse guidance.
- Easier error analysis: separate broad-class vs fine-class errors.

## Data Contracts
Input source:
- `antarctic_full_dataset.json`
- Thin-section images zip/folder

Training unit:
- One sample per thin-section image
- Prompt includes image + concise task instruction

Targets:
- Stage 1 target: `class1name`
- Stage 2 target: `classification`

## Model Strategy
- Stage 1 model: small/efficient multimodal model for broad separation.
- Stage 2 model: stronger multimodal model for fine class prediction.
- Keep answer format strict (`label_only`) for stable evaluation.

## Training Strategy
1. Build split files once (train/val/test), stratified by coarse class.
2. Train Stage 1 with coarse labels.
3. Train Stage 2 with fine labels.
4. Build router inference:
   - Predict coarse class from Stage 1
   - Predict fine class from Stage 2
   - (Optional) constrain fine candidates by Stage 1 output

## Evaluation Protocol
Primary metrics:
- Stage 1: accuracy, macro-F1
- Stage 2: accuracy, macro-F1
- End-to-end routed pipeline: accuracy, macro-F1

Ablation suggestions:
- Stage 2 unconstrained vs coarse-constrained
- Different prompts for Stage 1/Stage 2
- Label-only vs descriptive outputs

## Deliverables
- Reproducible data prep script
- Stage 1 train/eval script
- Stage 2 train/eval script
- Router inference script
- Single report table with all key metrics
