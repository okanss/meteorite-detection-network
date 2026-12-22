# Meteorite Detection Network

Code, metadata and manuscript for **hierarchical classification of meteorite thin-section images** from the
NASA Antarctic Search for Meteorites (ANSMET) database, using a patch-based Swin Transformer and a
parameter-efficient (LoRA) vision–language model, compared against a DenseNet121 baseline.

> Paper: *Hierarchical Meteorite Thin-Section Classification from the NASA Antarctic Meteorite Database Using
> Patch-Based Vision Transformers and Parameter-Efficient VLM Fine-Tuning* — see [`paper/`](paper/).

## What is in this repository

| Folder | Contents |
|---|---|
| [`data/`](data/) | Thin-section metadata (gzipped JSON), class distribution, label hierarchy. **No images.** |
| [`patch_swin/`](patch_swin/) | Patch-based Swin pipeline (`patch_swin_pipeline` package, CLI entry point, Colab notebooks) |
| [`densenet/`](densenet/) | DenseNet121 baseline notebooks (flat and hierarchical) |
| [`vlm_lora/`](vlm_lora/) | Llama-3.2-11B-Vision LoRA baseline (Unsloth): notebooks, stage-dataset scripts, evaluation |
| [`explainability/`](explainability/) | SHAP attribution package that produces Fig. 4 |
| [`webapp/`](webapp/) | Streamlit demo for the trained Patch-Swin model |
| [`paper/`](paper/) | LaTeX source of the manuscript |
| [`requirements/`](requirements/) | One requirements file per component |
| [`reruns/`](reruns/) | Rerun setup for the revision: DenseNet121 on the Swin split, Swin ablations, single-stage VLM with exact-label scoring (Colab notebook and fixed split files) |
| [`v7/`](v7/) | v7 revision (December 2026): fall-disjoint splits, label masks, predictions of every GPU run, result tables and the code that produces them. See [`v7/README.md`](v7/README.md). |
| [`v8/`](v8/) | v8 revision (December 2026): five adaptations of the vision–language model, the repetition of the best one on three splits, the protocol, predictions, result tables and the code. See [`v8/README.md`](v8/README.md). |
| [`v9/`](v9/) | v9 revision (December 2026): evaluation on unseen recorded falls with revised label masks and one image encoding, controlled exposure, learning curves, the frozen protocol, splits, masks, predictions, result tables and the code. See [`v9/README.md`](v9/README.md). |

## Quick start (Patch-Swin)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements/patch_swin.txt

export HMP_IMAGES_DIR=/path/to/thin_section_images      # see data/README.md
export HMP_DATASET_JSON=data/antarctic_ts_dataset.json.gz # default
export HMP_EPOCHS=5
cd patch_swin && python run_patch_swin.py
```

Hyper-parameters are controlled through `HMP_*` environment variables; see [`patch_swin/README.md`](patch_swin/README.md).

## Data

The images are **not** redistributed here. [`data/README.md`](data/README.md) describes the metadata, how it was
collected, and where the public ANSMET images can be obtained. ANSMET data are U.S. government works
(NASA JSC Astromaterials Acquisition and Curation Office) and are in the public domain; please credit the source.

## Trained weights

Checkpoints are too large for Git and will be attached to the repository's *Releases* page.

## Notebooks

Notebooks are committed **without outputs**. Most of them target Google Colab and read their configuration from
environment variables (`HMP_*`, `ANT_*`) with Drive paths as defaults; adjust them to your setup.

## License

Code: MIT (see [`LICENSE`](LICENSE)). ANSMET metadata and imagery: public domain (NASA). The IEEE class file
`paper/IEEEtran.cls` is distributed under its own license (LPPL).

## Citation

See [`CITATION.cff`](CITATION.cff).
