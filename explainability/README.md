# Fig. 4 production package — SHAP attributions of the stage-1 Swin model

This package produces Fig. 4 of *Hierarchical Classification of Meteorite Thin
Sections with Vision Models based on the NASA ANSMET database*: three real ANSMET
thin sections, the trained stage-1 model's SHAP heatmaps, its class probabilities,
a deletion test and a burned-in-label check.

The thin-section images are already included. **The only thing it needs from you
is the trained stage-1 model** (7 coarse groups, patch-based Swin-B). It has to run
where that model is.

## Option A — Google Colab (recommended if the model was trained in Colab)

1. Upload this folder (zipped) to Google Drive.
2. Open `run_in_colab.ipynb` in Colab and choose *Runtime → Change runtime type → GPU*.
3. Edit the two paths in cell 2 and cell 4 (package zip, checkpoint), then *Runtime → Run all*.
4. Download `results_fig4.zip` at the end (it is also copied next to the package zip in Drive).

## Option B — any machine with Python 3.9+ (GPU recommended)

```bash
cd explainability
./run_all.sh /path/to/stage1_checkpoint.pt
```

This installs `requirements.txt` and runs four steps:
1. a sanity check;
2. SHAP for the three images;
3. optionally, deletion curves over test images (step 3 runs only if `TEST_DIR` is set);
4. building the figure.

It writes `Fig-4-shap.pdf`, `Fig-4-shap.png` and `results_fig4.zip`.

Runtime: about 1–2 min per image on a Colab T4 GPU, about 3–4 min on an Apple-silicon
GPU, and much longer on CPU. Panel e over 100 test images takes about 1–2 h on a T4.

## Before running — please check three things against the training code

1. **Class order.** The model's 7 outputs must map to the class names in the
   same order. Default:
   `Achondrites, Carbonaceous chondrites, Ordinary chondrites, Enstatite chondrites, Irons, Stony-irons, Other chondrites`.
   If training used a different order (e.g. alphabetical from an `ImageFolder`),
   pass it: `CLASSES="Achondrites,Carbonaceous chondrites,..." ./run_all.sh ckpt.pt`
   (Colab: edit `CLASSES` in cell 4).
2. **Input transform.** Default: shorter edge resized to 256 px, centre 256 px
   square, split into 2×2 tiles of 128 px, each resized to 224 px, ImageNet
   mean/std. If the evaluation transform differs, define `preprocess()` in a
   `model_def.py` (copy `model_def_template.py`).
3. **Architecture / checkpoint format.** TorchScript files, full saved models
   and `state_dict`s (including `module.`, `_orig_mod.` and `model.` prefixes)
   are recognised automatically. If loading fails, paste the training model class
   and a `build_model(n_classes)` into `model_def.py` and run with
   `MODEL_DEF=model_def.py ./run_all.sh ckpt.pt`.

## Sanity check (step 1)

The script prints the top-3 predictions for each image before doing any SHAP.
The curated ANSMET classes are:

| Image | ANSMET classification | Expected stage-1 group |
|---|---|---|
| ALH 81261 | Acapulcoite | Achondrites |
| ALH 84191 | CM2 Chondrite | Carbonaceous chondrites |
| ALH 84206 | EH3 Chondrite | Enstatite chondrites |

If these are wrong, the class order or the input transform almost certainly
doesn't match training. Fix that before continuing, and don't swap in other images
to get correct predictions. If the training split is known, note whether these three
samples were in the training or the test set: the figure caption should say so.

## Optional: panel e over held-out test images

By default, panel e (deletion test) averages the three example images. For the
paper, average it over held-out test images instead:

```bash
TEST_DIR=/path/to/test_xn_images CURVE_LIMIT=100 ./run_all.sh /path/to/stage1_checkpoint.pt
```

## What to send back

`results_fig4.zip`. It contains the figure (PDF and PNG) and the raw outputs
(`figure_data/shap/*.npz`), so the figure can be rebuilt or restyled without
re-running the model.

## What the scripts compute

- `figure_scripts/shap_explain.py`: KernelSHAP (as in the Methods) over about 120
  SLIC superpixels per image, with masked superpixels replaced by a blurred copy.
  It uses 1,000 coalition samples and saves SHAP values for every class.
  - **Deletion test:** removes superpixels in SHAP order versus 5 random orders and
    records the predicted-group probability.
  - **Label check:** measures the share of |SHAP| that falls inside rectangles around
    the burned-in sample label and scale bar. If the model relies on the text, this
    share exceeds those rectangles' share of the image area.
- `figure_scripts/build_fig4.py`: draws the figure. It runs in DEMO mode (watermarked)
  whenever any of the three `.npz` files is missing.

## Image credit

Thin-section micrographs: NASA Johnson Space Center, Astromaterials Acquisition
and Curation Office / ANSMET (U.S. government work, public domain). Sources and
measured scale bars are listed in `figure_data/ansmet/provenance.json`. The
micrographs are cropped to exclude the burned-in labels. The only other edit is
the heatmap background in panel b: a greyscale copy with one uniform linear
brightness adjustment.
