#!/usr/bin/env python3
"""Writes V8_Colab.ipynb (v8: five VLM techniques, V8_Protocol.md) (run: python3 colab/make_notebook_v8.py). Kept as a script so the notebook can be regenerated."""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})



md(r"""
# Meteorite thin sections, v8: five ways to improve the VLM

This notebook runs the GPU jobs of v8 (`V8_Protocol.md`). Every choice is made on the validation falls of split 1, written to a `choice.json` before any test image is scored, and every result is kept.

| Phase | Jobs | A100 time |
|---|---|---|
| `v8smoke` | every new code path on 8 images per split | ~30 min |
| `v8a` | T3 (lighter, balanced fine-tuning), T4a (look-alike type pairs), T2 (classifiers on the VLM's internal features, fused with Swin) | ~9 h |
| `v8b` | T5 (reinforcement fine-tuning with a taxonomic reward), starting from the better of the v7 VLM and T3 | ~4 h |
| `v8c` | T4b (type descriptions); only after O.U. has approved them (`type_descriptions.csv` in the bundle) | ~4.3 h |
| `v8d` | confirmation on splits 2 and 3: the v7 VLM recipe (10 epochs) trained on each split, its internal features, the probe fused with Swin (T2, the best on split-1 validation) | ~23 h (split 2 is complete after ~11.5 h) |

T1 (the v7 32-type answers combined with Swin) needs no GPU and was run locally.

**Before the first run**, make a folder `meteorite_v8` in your Drive and upload `v8_bundle.zip` to it. The v7 folder `meteorite_v7` must still be there: v8 reads (never writes) the v7 VLM adapter, its features and the Swin scores from `meteorite_v7/runs`. The image archive is found as in v7.

**Order:** run cells 1–5 with `PHASES = 'v8smoke'`; if it ends without FAILED, set `PHASES = 'v8a,v8b'` and run cells 1–5 again. After a disconnect, run cells 1–5 again: finished jobs are skipped, training continues from its last saved epoch, scoring from its last answered image. To stop cleanly after the current job, create an empty file `STOP` in `meteorite_v8/runs/`. Then run cell 7 and put the zip in the project folder.

Keep this tab open unless your Colab plan has background execution.
""")

code(r"""
# 1 · Settings
WORK = '/content/drive/MyDrive/meteorite_v8'          # the v8 folder in Google Drive
V7RUNS = '/content/drive/MyDrive/meteorite_v7/runs'   # read only
IMAGES_ZIP_CANDIDATES = ['/content/drive/MyDrive/Antarctic_Meteorites/Data/antarctic_meteorite_images.zip',
                         '/content/drive/MyDrive/meteorite_v7/antarctic_meteorite_images.zip', f'{WORK}/antarctic_meteorite_images.zip']
PHASES = 'v8smoke'        # then 'v8a,v8b'; 'v8c' only after the type descriptions are approved; 'v8d' for the confirmation on splits 2 and 3
ALLOW_OTHER_GPU = False   # keep False: v7 and v8 VLM runs used an A100
HF_CACHE_ON_DRIVE = False
""")

code(r"""
# 2 · Mount Drive, check the GPU and the inputs
import os, subprocess, pathlib
from google.colab import drive
drive.mount('/content/drive')
gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
print('GPU:', gpu or 'none')
if 'A100' not in gpu and not ALLOW_OTHER_GPU:
    raise SystemExit('This is not an A100. Change the runtime type to A100 (or set ALLOW_OTHER_GPU = True).')
IMAGES_ZIP = next((p for p in IMAGES_ZIP_CANDIDATES if os.path.exists(p)), None)
need = {'v8_bundle.zip': f'{WORK}/v8_bundle.zip', 'image archive': IMAGES_ZIP or '/missing',
        'v7 VLM adapter': f'{V7RUNS}/V_masked_B0/adapter/adapter_config.json', 'v7 VLM 32-type validation scores': f'{V7RUNS}/V_masked_B0_only32_val/val_label_scores.npz',
        'v7 features, original model': f'{V7RUNS}/V_feat_base/features_done.json', 'v7 features, fine-tuned model': f'{V7RUNS}/V_feat_tuned/features_done.json',
        'Swin, split 1': f'{V7RUNS}/S_resizeA_masked_B0/val_logits.npz', 'Swin, split 2': f'{V7RUNS}/I_basetest_s1/test_logits.npz', 'Swin, split 3': f'{V7RUNS}/I_basetest_s2/test_logits.npz'}
for k, p in need.items():
    print(f"{'OK     ' if os.path.exists(p) else 'MISSING'}  {k}")
if not all(os.path.exists(p) for p in need.values()):
    raise SystemExit('Something is missing (see above).')
RUNS = f'{WORK}/runs'; os.makedirs(RUNS, exist_ok=True)
""")

code(r"""
# 3 · Unpack the bundle and the images on the Colab machine (checksums verified)
import zipfile, hashlib, shutil
V8, IMG, VAR = '/content/v8', '/content/images', '/content/variants'
shutil.rmtree(V8, ignore_errors=True)
with zipfile.ZipFile(f'{WORK}/v8_bundle.zip') as z:
    z.extractall('/content')
bad = []
for line in open(f'{V8}/SHA256SUMS.txt'):
    digest, name = line.split(None, 1); name = name.strip()
    if hashlib.sha256(open(f'{V8}/{name}', 'rb').read()).hexdigest() != digest:
        bad.append(name)
print('bundle files:', 'all checksums OK' if not bad else f'CHECKSUM MISMATCH: {bad}')
if bad: raise SystemExit('Re-upload v8_bundle.zip')
os.makedirs(IMG, exist_ok=True)
if len(os.listdir(IMG)) < 7555:
    with zipfile.ZipFile(IMAGES_ZIP) as z:
        for m in z.infolist():
            name = pathlib.PurePosixPath(m.filename).name
            if m.is_dir() or not name or name.startswith('.') or pathlib.Path(name).suffix.lower() not in {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.webp'}:
                continue
            if not os.path.exists(f'{IMG}/{name}'):
                with z.open(m) as s, open(f'{IMG}/{name}', 'wb') as d:
                    shutil.copyfileobj(s, d)
print('images on disk:', len(os.listdir(IMG)), '(expected 7555)')
""")

code(r"""
# 4 · Software: the same stack as v7 (about 5 min)
PY = '/content/venv_mar/bin/python'
if not os.path.exists(PY):
    !pip -q install uv
    !uv venv /content/venv_mar --python 3.12
    !uv pip install --python {PY} --exclude-newer 2026-03-26 "unsloth==2026.3.15" "transformers==4.56.2" "torch==2.10.0" scikit-learn pandas pillow scikit-image opencv-python-headless
    !uv pip install --python {PY} --no-deps "timm==1.0.31"
!{PY} -c "import torch, transformers, unsloth, peft; print('torch', torch.__version__, '| transformers', transformers.__version__, '| unsloth', unsloth.__version__, '| peft', peft.__version__, '| cuda', torch.cuda.is_available())"
os.environ['HF_HOME'] = f'{WORK}/hf' if HF_CACHE_ON_DRIVE else '/content/hf'
QUEUE = f"cd {V8} && python3 scripts/run_queue_v8.py --v7 {V8} --runs {RUNS} --v7runs {V7RUNS} --images {IMG} --variants {VAR} --py {PY} --sys-py python3 --workers 8"
""")

code(r"""
# 5 · Run the queue (re-run cells 1-5 after any interruption; finished jobs are skipped)
!{QUEUE} --phases {PHASES}
""")

code(r"""
# 6 · Progress (starts no job)
import pandas as pd
!{QUEUE} --phases v8smoke,v8a,v8b,v8c,v8d --list
st = f'{RUNS}/jobs_status.csv'
if os.path.exists(st):
    print(pd.read_csv(st).tail(15).to_string(index=False))
""")

code(r"""
# 7 · Pack the results for download (no model weights, no features): creates meteorite_v8/v8_results_<date>.zip in Drive
import time
stamp = time.strftime('%Y%m%d_%H%M')
out = f'{WORK}/v8_results_{stamp}.zip'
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
Path(__file__).with_name("V8_Colab.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote V8_Colab.ipynb with", len(cells), "cells")
