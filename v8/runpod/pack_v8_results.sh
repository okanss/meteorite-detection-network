#!/bin/bash
# Packs the v8 results without model weights or features: /workspace/v8_results_<date>.zip
set -eu
cd /workspace && STAMP=$(date -u +%Y%m%d_%H%M) && /root/venv_mar/bin/python -I - "$STAMP" <<'P'
import os, sys, zipfile, pathlib
out = f'/workspace/v8_results_{sys.argv[1]}.zip'; skip = {'.pth', '.safetensors', '.bin', '.pt'}
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk('/workspace/v8_runs'):
        dirs[:] = [d for d in dirs if d != 'trainer']
        for f in files:
            if pathlib.Path(f).suffix not in skip:
                p = os.path.join(root, f); z.write(p, os.path.relpath(p, '/workspace'))
print('wrote', out, f'({os.path.getsize(out) / 1e6:.0f} MB)')
P
