#!/bin/bash
# v8 on one RunPod GPU pod (V8_Protocol.md): software, inputs and checks. Safe to run again, e.g. after a pod restart.
# Expects in /workspace: v8_bundle.zip, antarctic_meteorite_images.zip, v7_inputs_for_v8.zip
set -eu
W=/workspace; export HF_HOME=$W/hf
PY=/root/venv_mar/bin/python          # on the container disk: rebuilt after a restart (about 5 min)
say() { echo "$(date -u +%FT%TZ) $*"; }

# 1 software: the stack of the v7 runs (unsloth 2026.3.15, transformers 4.56.2, torch 2.10.0)
if [ ! -x "$PY" ]; then
  say "building the Python environment"
  pip install -q --break-system-packages uv
  uv venv /root/venv_mar --python 3.12
  uv pip install --python $PY --exclude-newer 2026-03-26 "unsloth==2026.3.15" "transformers==4.56.2" "torch==2.10.0" \
      scikit-learn pandas pillow scikit-image opencv-python-headless
  uv pip install --python $PY --no-deps "timm==1.0.31"
fi
$PY -c "import torch, transformers, unsloth, peft, cv2; print('torch', torch.__version__, '| transformers', transformers.__version__, '| unsloth', unsloth.__version__, '| peft', peft.__version__, '| cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 2 the v8 bundle (code, splits, masks, protocol), checksums verified
for f in v8_bundle.zip antarctic_meteorite_images.zip v7_inputs_for_v8.zip; do [ -f $W/$f ] || { say "MISSING $W/$f"; exit 1; }; done
rm -rf $W/v8 && $PY -I -c "import zipfile; zipfile.ZipFile('$W/v8_bundle.zip').extractall('$W')"
(cd $W/v8 && sha256sum -c --quiet SHA256SUMS.txt) && say "bundle checksums OK"

# 3 the images, flat in /workspace/images
if [ "$(ls $W/images 2>/dev/null | wc -l)" -lt 7555 ]; then
  say "unpacking the images"
  $PY -I - <<'P'
import zipfile, pathlib, shutil, os
dst = pathlib.Path('/workspace/images'); dst.mkdir(exist_ok=True)
with zipfile.ZipFile('/workspace/antarctic_meteorite_images.zip') as z:
    for m in z.infolist():
        n = pathlib.PurePosixPath(m.filename).name
        if m.is_dir() or not n or n.startswith('.') or pathlib.Path(n).suffix.lower() not in {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.webp'}:
            continue
        if not (dst / n).exists():
            with z.open(m) as s, open(dst / n, 'wb') as d:
                shutil.copyfileobj(s, d)
P
fi
say "images on disk: $(ls $W/images | wc -l) (expected 7555)"

# 4 the v7 results that v8 reads (VLM adapter, VLM features, Swin scores, 32-type validation scores)
if [ ! -f $W/v7runs/.complete ]; then
  rm -rf $W/v7runs && $PY -I -c "import zipfile; zipfile.ZipFile('$W/v7_inputs_for_v8.zip').extractall('$W')"
  (cd $W/v7runs && sha256sum -c --quiet SHA256SUMS.txt) && touch $W/v7runs/.complete && say "v7 inputs checksums OK"
fi
say "setup finished; start the jobs with: bash $W/run_v8.sh v8smoke"
