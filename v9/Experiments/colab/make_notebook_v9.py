#!/usr/bin/env python3
"""Writes V9_Colab.ipynb (v9: V9_Protocol.md) (run: python3 colab/make_notebook_v9.py). Kept as a script so the notebook can be regenerated."""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(keepends=True)})


md(r"""
# Meteorite thin sections, v9: corrected benchmark, controlled exposure, learning curves

This notebook runs the GPU jobs of v9 (`V9_Protocol.md`, in the bundle). All models are whole-image Swin models trained as in v7, plus a frozen DINOv2 baseline, on images re-encoded in one way (JPEG quality 95, full colour resolution) with the corrected label masks.

| Phase | Jobs | A100 time |
|---|---|---|
| `v9smoke` | every new code path on a few images | ~20 min |
| `v9a` | B1 principal benchmark (Swin and balanced Swin, 3 splits × 3 seeds) and B2 matched preprocessing (visible vs covered labels, image-level / meteorite-disjoint / fall-disjoint) | ~5 h |
| `v9b` | B3 controlled exposure, B4 grouped 5-fold cross-validation, B6 sample diversity | ~3 h |
| `v9c` | B5 learning curves over training falls | ~2 h |
| `v9d` | B7 DINOv2, B8 timing of Swin and of the v8 combination, B9 meteorites classified after March 2026 | ~1 h |

**Before the first run**, make a folder `meteorite_v9` in your Drive and upload `v9_bundle.zip` to it, or its parts `v9_bundle.zip.part00`, `part01`, ... with `v9_bundle.zip.sha256`. The image archive is found as in v7 and v8. The v7 folder `meteorite_v7` must still be there: the timing job (B8) reads the v7 VLM adapter from `meteorite_v7/runs` (read only).

**Order:** run cells 1–5 with `PHASES = 'v9smoke'`; if it ends without FAILED, set `PHASES = 'v9a,v9b,v9c,v9d'` and run cells 1–5 again. After a disconnect, run cells 1–5 again: finished jobs are skipped and a training run continues from its last epoch. To stop cleanly after the current job, create an empty file `STOP` in `meteorite_v9/runs/`. At the end run cell 7 (it needs no other cell) and put the zip in the project folder.

Keep this tab open unless your Colab plan has background execution.
""")

code(r"""
# 1 · Settings
WORK = '/content/drive/MyDrive/meteorite_v9'          # the v9 folder in Google Drive
V7RUNS = '/content/drive/MyDrive/meteorite_v7/runs'   # read only (v7 VLM adapter, for the timing job)
IMAGES_ZIP_CANDIDATES = ['/content/drive/MyDrive/Antarctic_Meteorites/Data/antarctic_meteorite_images.zip',
                         '/content/drive/MyDrive/meteorite_v7/antarctic_meteorite_images.zip', f'{WORK}/antarctic_meteorite_images.zip']
PHASES = 'v9smoke'        # then 'v9a,v9b,v9c,v9d'
ALLOW_OTHER_GPU = False   # keep False: v7 and v8 ran on A100s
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
import glob
PARTS = sorted(glob.glob(f'{WORK}/v9_bundle.zip.part*'))   # the bundle is uploaded in parts of 9 MB
need = {'v9_bundle.zip (parts and checksum)': PARTS[0] if PARTS and os.path.exists(f'{WORK}/v9_bundle.zip.sha256') else (f'{WORK}/v9_bundle.zip' if os.path.exists(f'{WORK}/v9_bundle.zip') else '/missing'),
        'image archive': IMAGES_ZIP or '/missing', 'v7 VLM adapter': f'{V7RUNS}/V_masked_B0/adapter/adapter_config.json'}
for k, p in need.items():
    print(f"{'OK     ' if os.path.exists(p) else 'MISSING'}  {k}")
if not all(os.path.exists(p) for p in need.values()):
    raise SystemExit('Something is missing (see above).')
RUNS = f'{WORK}/runs'; os.makedirs(RUNS, exist_ok=True)
""")

code(r"""
# 3 · Unpack the bundle and the images on the Colab machine (checksums verified)
import zipfile, hashlib, shutil
V9, IMG, VAR = '/content/v9', '/content/images', '/content/variants'
shutil.rmtree(V9, ignore_errors=True)
BUNDLE = f'{WORK}/v9_bundle.zip'
if PARTS:                                       # join the parts and check the joined file against the recorded checksum
    BUNDLE = '/content/v9_bundle.zip'
    with open(BUNDLE, 'wb') as d:
        for part in PARTS:
            with open(part, 'rb') as s:
                shutil.copyfileobj(s, d)
    want = open(f'{WORK}/v9_bundle.zip.sha256').read().split()[0]; have = hashlib.sha256(open(BUNDLE, 'rb').read()).hexdigest()
    print(f'bundle joined from {len(PARTS)} parts:', 'checksum OK' if want == have else 'CHECKSUM MISMATCH')
    if want != have: raise SystemExit('Re-upload the bundle parts')
with zipfile.ZipFile(BUNDLE) as z:
    z.extractall('/content')
if os.path.exists(f'{V9}/TEST_BUNDLE.txt'):
    raise SystemExit('This is a test bundle (' + open(f'{V9}/TEST_BUNDLE.txt').read().strip() + '). Upload the release bundle.')
bad = []
for line in open(f'{V9}/SHA256SUMS.txt'):
    digest, name = line.split(None, 1); name = name.strip()
    if hashlib.sha256(open(f'{V9}/{name}', 'rb').read()).hexdigest() != digest:
        bad.append(name)
print('bundle files:', 'all checksums OK' if not bad else f'CHECKSUM MISMATCH: {bad}')
if bad: raise SystemExit('Re-upload v9_bundle.zip')
if os.path.exists(f'{V9}/V9_Protocol.sha256'):
    rec = open(f'{V9}/V9_Protocol.sha256').read().split(); want, n = rec[0], int(rec[3].split('-')[1])   # hash of the frozen lines 1-n
    have = hashlib.sha256(''.join(open(f'{V9}/V9_Protocol.md', encoding='utf-8').readlines()[:n]).encode()).hexdigest()
    print('protocol:', 'frozen part unchanged' if want == have else 'FROZEN PART CHANGED')
    if want != have: raise SystemExit('The frozen part of V9_Protocol.md differs from its checksum.')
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
# 4 · Software: the same stack as v7 and v8 (about 5 min)
PY = '/content/venv_mar/bin/python'
if not os.path.exists(PY):
    !pip -q install uv
    !uv venv /content/venv_mar --python 3.12
    !uv pip install --python {PY} --exclude-newer 2026-03-26 "unsloth==2026.3.15" "transformers==4.56.2" "torch==2.10.0" scikit-learn pandas pillow scikit-image opencv-python-headless
    !uv pip install --python {PY} --no-deps "timm==1.0.31"
!{PY} -c "import torch, transformers, unsloth, peft, timm; print('torch', torch.__version__, '| transformers', transformers.__version__, '| unsloth', unsloth.__version__, '| timm', timm.__version__, '| cuda', torch.cuda.is_available())"
!python3 -c "import cv2; assert hasattr(cv2, 'IMWRITE_JPEG_SAMPLING_FACTOR'); print('OpenCV', cv2.__version__, 'writes 4:4:4 JPEG')"
os.environ['HF_HOME'] = f'{WORK}/hf' if HF_CACHE_ON_DRIVE else '/content/hf'
QUEUE = f"cd {V9} && python3 scripts/run_queue_v9.py --v9 {V9} --runs {RUNS} --v7runs {V7RUNS} --images {IMG} --variants {VAR} --py {PY} --sys-py python3 --workers 8"
""")

code(r"""
# 5 · Run the queue (re-run cells 1-5 after any interruption; finished jobs are skipped)
!{QUEUE} --phases {PHASES}
""")

code(r"""
# 6 · Progress (starts no job)
import pandas as pd
!{QUEUE} --phases v9smoke,v9a,v9b,v9c,v9d --list
st = f'{RUNS}/jobs_status.csv'
if os.path.exists(st):
    print(pd.read_csv(st).tail(15).to_string(index=False))
""")

code(r"""
# 7 · Pack the results for download (no model weights): creates meteorite_v9/v9_results_<date>.zip in Drive. Needs no other cell.
import os, time, zipfile, pathlib
from google.colab import drive
drive.mount('/content/drive')
WORK = '/content/drive/MyDrive/meteorite_v9'; RUNS = f'{WORK}/runs'
stamp = time.strftime('%Y%m%d_%H%M'); out = f'{WORK}/v9_results_{stamp}.zip'; skip_ext = {'.pth', '.safetensors', '.bin', '.pt'}
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk(RUNS):
        for f in files:
            if pathlib.Path(f).suffix in skip_ext:
                continue
            p = os.path.join(root, f); z.write(p, os.path.relpath(p, WORK))
print('wrote', out, f'({os.path.getsize(out) / 1e6:.0f} MB). Download it and put it in the project folder.')
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100", "machine_shape": "hm"}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
Path(__file__).with_name("V9_Colab.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote V9_Colab.ipynb with", len(cells), "cells")
