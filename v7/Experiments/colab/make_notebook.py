#!/usr/bin/env python3
"""Writes V7_Colab.ipynb (run: python3 make_notebook.py). Kept as a script so the notebook can be regenerated."""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md(r"""
# Meteorite thin sections, v7 revision: all GPU runs

This notebook runs every model of the v7 revision: Swin, DenseNet and the vision–language model (VLM). It uses the new fall-disjoint splits and the annotation-masked images. All results are written to your Google Drive.

**Before the first run**, make a folder in your Drive, called `meteorite_v7` by default, and upload:

| File | Size | Needed for |
|---|---|---|
| `v7_bundle.zip` | ~7 MB | everything: code, splits, annotation masks |
| `antarctic_meteorite_images.zip` | 2.7 GB | everything. Skip it if it is already at `MyDrive/Antarctic_Meteorites/Data/` (cell 1 looks there first). |
| `v7_protocolA_ckpts.zip` | ~200 MB | optional: scores the two December Swin checkpoints |
| `v2_adapter.zip` | ~450 MB | optional: scores the December VLM on masked images |

**Runtime:** Runtime → Change runtime type → **A100 GPU**, with High-RAM. Every v7 model must run on the same GPU type, so cell 2 stops if the GPU isn't an A100.

**Order:**
1. Run cells 1–5 with `PHASES = 'smoke'` (about 30 min). This checks every code path on a few images and times one real Swin epoch.
2. Run cell 6 to see the time estimate.
3. Set `PHASES = 'smoke,1,2,4,5,3'` and run cells 1–5 again. The phases run in the order you write them, and finished jobs are skipped.
   - Phases 1 and 2 are the full plan, about 35–40 GPU hours.
   - Phases 4 and 5 try to improve the results on unseen meteorites, about 4 GPU hours.
   - Phase 3 is four short VLM label checks and the extra VLM run, about 13 GPU hours.

**Phases 4 and 5** compare training setups: falls and types balanced, stronger image variation, and all images at one physical scale. Each setup is trained on three splits and judged on validation images only. The rule in `scripts/11_select_improvement.py` then picks one, and phase 5 scores that setup and the baseline on the test images. Please don't change the rule or add setups after phase 5 has run.

**Phase 3, label checks** (about 25 min each; they need `v2_adapter.zip`), score the December VLM on the old test images four more times:
- `VA_testq95_test`: only re-saved as JPEG;
- `VA_testrandom_test`: random areas covered, labels visible;
- `VA_testannot_test`: only the labels visible, the rock covered;
- `VA_testid_test`: the meteorite number covered, the scale bar visible.

The first two show whether its drop on label-masked images comes from the missing labels or from changing the images. The last two test directly whether it reads the labels.

**Phase 3, the extra VLM run** (`V_orig_B0`), trains the VLM on the original images, with the burned-in labels visible, on the same fall-disjoint split as `V_masked_B0`. The December VLM against `V_orig_B0` shows the effect of the split. `V_orig_B0` against `V_masked_B0` shows the effect of hiding the labels.

**If phases 1,2 are already running with the older `v7_bundle.zip`:** don't stop them. Upload the new `v7_bundle.zip` to the Drive folder and choose *Replace*; the running session doesn't read that file again. The next time you run cells 1–5, use `PHASES = 'smoke,1,2,4,5,3'`. If phases 1,2 finish in the same session, run cell 5b instead.

**Phase 6** (added 17 Dec) scores the label-hidden VLM `V_masked_B0` again, with its answer limited to the 32 types that Swin can choose from, and tests two simple classifiers on the VLM's internal features (original model: three splits; fine-tuned model: split 1). It needs no training, takes about 3–4 GPU hours and changes none of the earlier results. Run it with cell 5c, or set `PHASES = '3,6'` and run cells 1–5 in a new session.

**After a disconnect or the session time limit**, run cells 1–5 again. Finished jobs are skipped. The job that was interrupted continues from its last saved epoch (Swin and VLM training) or its last answered image (VLM scoring).

**To stop cleanly** after the current job, create an empty file `STOP` in `meteorite_v7/runs/`, and delete it before restarting.

Keep this tab open unless your Colab plan has background execution.
""")

code(r"""
# 1 · Settings
WORK = '/content/drive/MyDrive/meteorite_v7'     # the folder you created in Google Drive
IMAGES_ZIP_CANDIDATES = ['/content/drive/MyDrive/Antarctic_Meteorites/Data/antarctic_meteorite_images.zip',
                         f'{WORK}/antarctic_meteorite_images.zip']
PHASES = 'smoke'          # first 'smoke'; then 'smoke,1,2,4,5,3' (everything, in this order). Single phases such as '3' also work.
SWIN_EPOCHS = 20          # fixed in advance; the checkpoint is chosen on validation accuracy
ALLOW_OTHER_GPU = False   # keep False: all v7 runs should use the same GPU type (A100)
HF_CACHE_ON_DRIVE = False # True keeps the 8 GB VLM base model on Drive instead of downloading it every session
""")

code(r"""
# 2 · Mount Drive, check the GPU and the input files
import os, subprocess, pathlib
from google.colab import drive
drive.mount('/content/drive')
gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                     capture_output=True, text=True).stdout.strip()
print('GPU:', gpu or 'none')
if 'A100' not in gpu and not ALLOW_OTHER_GPU:
    raise SystemExit('This is not an A100. Change the runtime type to A100 (or set ALLOW_OTHER_GPU = True).')
IMAGES_ZIP = next((p for p in IMAGES_ZIP_CANDIDATES if os.path.exists(p)), None)
need = {'v7_bundle.zip': os.path.exists(f'{WORK}/v7_bundle.zip'), 'antarctic_meteorite_images.zip': IMAGES_ZIP is not None}
opt = {'v7_protocolA_ckpts.zip': os.path.exists(f'{WORK}/v7_protocolA_ckpts.zip'), 'v2_adapter.zip': os.path.exists(f'{WORK}/v2_adapter.zip')}
for k, v in {**need, **opt}.items():
    print(f"{'OK     ' if v else ('MISSING' if k in need else 'absent ')}  {k}")
if not all(need.values()):
    raise SystemExit(f'Upload the missing files to {WORK} first.')
RUNS = f'{WORK}/runs'; os.makedirs(RUNS, exist_ok=True)
""")

code(r"""
# 3 · Unpack the bundle and the images on the Colab machine (checksums verified)
import zipfile, hashlib, shutil
V7, IMG, VAR = '/content/v7', '/content/images', '/content/variants'
shutil.rmtree(V7, ignore_errors=True)
with zipfile.ZipFile(f'{WORK}/v7_bundle.zip') as z:
    z.extractall('/content')
bad = []
for line in open(f'{V7}/SHA256SUMS.txt'):
    digest, name = line.split(None, 1); name = name.strip()
    if hashlib.sha256(open(f'{V7}/{name}', 'rb').read()).hexdigest() != digest:
        bad.append(name)
print('bundle files:', 'all checksums OK' if not bad else f'CHECKSUM MISMATCH: {bad}')
if bad: raise SystemExit('Re-upload v7_bundle.zip')

os.makedirs(IMG, exist_ok=True)
if len(os.listdir(IMG)) < 7555:
    h = hashlib.sha256()
    with open(IMAGES_ZIP, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    print('image archive sha256', h.hexdigest()[:16], '(expected d47ef2c07df71348)')
    with zipfile.ZipFile(IMAGES_ZIP) as z:
        for m in z.infolist():
            name = pathlib.PurePosixPath(m.filename).name
            if m.is_dir() or not name or name.startswith('.') or pathlib.Path(name).suffix.lower() not in {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.webp'}:
                continue
            if not os.path.exists(f'{IMG}/{name}'):
                with z.open(m) as s, open(f'{IMG}/{name}', 'wb') as d:
                    shutil.copyfileobj(s, d)
print('images on disk:', len(os.listdir(IMG)), '(expected 7555)')

for zname, dest in (('v7_protocolA_ckpts.zip', '/content/ckpt'), ('v2_adapter.zip', '/content/v2_adapter')):
    if os.path.exists(f'{WORK}/{zname}') and not os.path.exists(dest):
        with zipfile.ZipFile(f'{WORK}/{zname}') as z:
            z.extractall(dest)
        print('unpacked', zname)
""")

code(r"""
# 4 · Software: the March 2026 stack used for the December RunPod runs (about 5 min)
PY = '/content/venv_mar/bin/python'
if not os.path.exists(PY):
    !pip -q install uv
    !uv venv /content/venv_mar --python 3.12
    !uv pip install --python {PY} --exclude-newer 2026-03-26 "unsloth==2026.3.15" "transformers==4.56.2" "torch==2.10.0" scikit-learn pandas pillow scikit-image opencv-python-headless
    !uv pip install --python {PY} --no-deps "timm==1.0.31"
!{PY} -c "import torch, timm, transformers, unsloth, skimage, cv2; print('torch', torch.__version__, '| timm', timm.__version__, '| transformers', transformers.__version__, '| unsloth', unsloth.__version__, '| cuda', torch.cuda.is_available())"
os.environ['HF_HOME'] = f'{WORK}/hf' if HF_CACHE_ON_DRIVE else '/content/hf'
QUEUE = (f"cd {V7} && python3 scripts/run_queue.py --v7 {V7} --runs {RUNS} --images {IMG} --variants {VAR} --py {PY} "
         f"--sys-py python3 --ckpt-dir /content/ckpt --v2-adapter /content/v2_adapter --swin-epochs {SWIN_EPOCHS} --workers 8")
""")

code(r"""
# 5 · Run the queue (re-run cells 1-5 after any interruption; finished jobs are skipped)
!{QUEUE} --phases {PHASES}
""")

code(r"""
# 5b · Only if phases 1,2 were started with the older bundle and have finished in this session: improvement runs, VLM label checks, extra VLM run
with zipfile.ZipFile(f'{WORK}/v7_bundle.zip') as z:
    z.extractall('/content')
if 'VA_testannot_test' not in open(f'{V7}/scripts/run_queue.py').read():
    raise SystemExit('This is still the older bundle. Upload the new v7_bundle.zip to Drive (Replace) and run this cell again.')
!{QUEUE} --phases smoke,4,5,3
""")

code(r"""
# 5c · Two VLM tests without training: answers limited to the 32 types, and types from the VLM's internal features (needs the v7_bundle.zip of 17 Dec, evening)
# You can start this cell while cell 5 is still running: Colab runs it afterwards.
with zipfile.ZipFile(f'{WORK}/v7_bundle.zip') as z:
    z.extractall('/content')
if 'V_feat_base' not in open(f'{V7}/scripts/run_queue.py').read():
    raise SystemExit('This is still the older bundle. Upload the new v7_bundle.zip to Drive and run this cell again.')
!{QUEUE} --phases 6
""")

code(r"""
# 6 · Progress and time estimate (run cells 1-4 first in a new session; this cell starts no job)
import pandas as pd
!{QUEUE} --phases smoke,1,2,4,5,3,6 --list
st = f'{RUNS}/jobs_status.csv'
if os.path.exists(st):
    print(pd.read_csv(st).tail(15).to_string(index=False))
h = f'{RUNS}/timing_swin_1epoch/training_history.csv'
if os.path.exists(h):
    sec = float(pd.read_csv(h)['seconds'].iloc[0])
    n_swin = 18   # Swin trainings in phases 1 and 2
    print(f'\nOne Swin epoch on this GPU: {sec/60:.1f} min. Swin trainings in phases 1-2: about {n_swin * SWIN_EPOCHS * sec / 3600:.0f} h '
          f'(+ ~9.5 h VLM, ~2 h DenseNet, ~2 h scoring and SHAP). Phases 4-5 (improvement runs): about 4 h. Phase 3 (VLM label checks, extra VLM run): about 13 h.')
""")

code(r"""
# 7 · Pack the results for download (no model weights): creates meteorite_v7/v7_results_<date>.zip in Drive
import time
stamp = time.strftime('%Y%m%d_%H%M')
out = f'{WORK}/v7_results_{stamp}.zip'
skip_ext = {'.pth', '.safetensors', '.bin', '.pt'}
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk(RUNS):
        dirs[:] = [d for d in dirs if d not in ('trainer',)]
        for f in files:
            if pathlib.Path(f).suffix in skip_ext:
                continue
            p = os.path.join(root, f)
            z.write(p, os.path.relpath(p, WORK))
print('wrote', out, f'({os.path.getsize(out) / 1e6:.0f} MB). Download it and put it in the project folder.')
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100", "machine_shape": "hm"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
Path(__file__).with_name("V7_Colab.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote V7_Colab.ipynb with", len(cells), "cells")
