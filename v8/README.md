# v8 revision: adaptations of the vision–language model

This folder holds the code, protocol, predictions and result tables of v8 (December 2026). v8 tests whether five ways of adapting the fine-tuned vision–language model (VLM; Llama-3.2-11B-Vision with LoRA) make it better than the whole-image Swin model on meteorites from unseen falls.
- **Split 1:** all five adaptations were run on fall-disjoint split 1.
- **Splits 2 and 3:** the adaptation with the best validation score was repeated on these splits.

v8 builds on [`../v7/`](../v7/): it reads the v7 predictions, the v7 VLM and the Swin scores from there.

**Not included:**
- the thin-section images (available from NASA's Antarctic Meteorite Classification Database, https://curator.jsc.nasa.gov/antmet/);
- model weights and LoRA adapters, including the tokenizer files that were saved with them;
- the manuscript files;
- the draft type descriptions for T4b, which await expert review.

## Protocol and reports
| File | Content |
|---|---|
| `V8_Protocol.md` | The rules, written on 18 December 2026 before any v8 result existed. Dated notes are added at its end. `V8_Protocol.sha256` holds the checksum of the original text (lines 1–42). |
| `V8_Statistics_Split1.md` | The five adaptations on split 1 (family J) and the look-alike analysis |
| `V8_Statistics_Confirmation.md` | The selected adaptation on splits 2 and 3 (family K) and the mean of the three splits |

## The adaptations
| | What | Code |
|---|---|---|
| T1 | 32-type answers of the v7 VLM averaged with Swin, or limited to Swin's top k types (CPU) | `scripts/v8_01_restricted_fusion.py` |
| T2 | Classifier on the VLM's internal representations (wider penalty grid), averaged with Swin | `code/vlm/vlm_features.py`, `code/vlm/vlm_feature_probe.py` |
| T3 | Shorter fine-tuning (3 epochs), types and falls drawn evenly | `code/vlm/vlm_single_stage.py` |
| T4a | T3 plus two-choice questions for look-alike types | `scripts/v8_02_lookalike_pairs.py`, `lookalike_pairs.csv` |
| T4b | T3 plus type descriptions (not run; waits for expert approval of the descriptions) | – |
| T5 | Reinforcement fine-tuning with a taxonomic reward | `code/vlm/vlm_rl.py` |

Every model is read out by scoring the 32 type names (`code/vlm/vlm_label_scores.py`). Choices are made on validation falls (`code/vlm/v8_choose.py`) and saved to `choice.json` before the test falls are scored.

## Folders
| Folder | Content |
|---|---|
| `Experiments/code/`, `Experiments/scripts/` | The code that ran. Most files are identical to `../v7/Experiments/`; new or changed for v8: `code/v8eval.py` and `code/vlm/` (`vlm_single_stage.py`, `vlm_label_scores.py`, `vlm_features.py`, `vlm_feature_probe.py`, `vlm_rl.py`, `v8_choose.py`), `scripts/run_queue_v8.py` and `scripts/v8_0*.py` |
| `Experiments/colab/` | `V8_Colab.ipynb` (the notebook that ran the GPU jobs), the scripts that build it and the code bundle |
| `Experiments/splits/`, `Experiments/scale/` | Identical copies of the v7 files, so that the code bundle can be built from this folder |
| `Experiments/results_20261220_0531/runs/` | Predictions and probabilities, choices, metrics, manifests and logs of every v8 GPU job. `jobs_status.csv` lists the jobs. |
| `Experiments/results_local/T1_fusion/` | T1, computed on the CPU |
| `Experiments/analysis_v8/` | Result tables with 95% bootstrap intervals, and the comparisons (families J and K) |
| `Figures/src/` | Scripts for Fig. 3 and Supplementary Fig. 4 of manuscript v8. They add the v8 combination to the v7 figures. |
| `runpod/` | Scripts for running the same queue on a RunPod GPU pod. The v8 results were produced on Google Colab instead. |

## GPU jobs
- **Hardware:** Google Colab, NVIDIA A100 with 40 GB. The end of the split 2 training ran on an A100 with 80 GB after an interruption (protocol note 4).
- **Software:** the same stack as v7 (torch 2.10.0, transformers 4.56.2, unsloth 2026.3.15, timm 1.0.31).
- **Queue phases:** `v8smoke`, `v8a` (T3, T4a, T2), `v8b` (T5), `v8c` (T4b, not run) and `v8d` (the repetition on splits 2 and 3).

## Reproducing the tables and figures (CPU, about a minute)
Run from `v8/Experiments/`:
```bash
python3 scripts/v8_03_statistics.py --v8runs results_20261220_0531/runs --t1 results_local/T1_fusion \
    --v7runs ../../v7/Experiments/results_20261218/runs --root ../../v7 --out analysis_v8
python3 scripts/v8_04_confirmation.py --v8runs results_20261220_0531/runs \
    --v7runs ../../v7/Experiments/results_20261218/runs --root ../../v7 --out analysis_v8
cd ../Figures/src && python3 fig3.py && python3 figS4.py
```

Before upload, these commands were run on this folder. They reproduce every file in `analysis_v8/` byte for byte, and both figures exactly.

`V8_Statistics_Split1.md` refers to an earlier results folder, `results_20261218_2322`. It held the split 1 jobs only, and its files are identical to the corresponding files here.
