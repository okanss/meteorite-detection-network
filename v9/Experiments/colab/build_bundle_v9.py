#!/usr/bin/env python3
"""Builds colab/upload/v9_bundle.zip for V9_Colab.ipynb: a folder v9/ with
  code/        the v8 code (swin/, vlm/, densenet/, explain/, common.py, ...) plus code_v9 (v9/, dino/)
  scripts/     run_queue.py (v7, unchanged) and run_queue_v9.py
  splits/      fall-disjoint and meteorite-disjoint splits 1-3 (v7), the image-level split swin_min50.csv (v6 Protocol A), and splits_v9/*
  masks_v9/    masks/ (corrected masks, one PNG per image) and masks_new_records/ (the 33 images classified after March 2026)
  new_records/ the 33 original images of the meteorites classified after March 2026
  V9_Protocol.md, V9_Protocol.sha256, SHA256SUMS.txt
    python3 colab/build_bundle_v9.py [--masks-dir DIR --new-masks-dir DIR --out FILE]   (run from v9/Experiments)
The defaults are the corrected masks of the mask audit; other mask folders are for code tests only (the bundle then says so)."""
import argparse
import hashlib
import zipfile
from pathlib import Path

E = Path(__file__).resolve().parents[1]; V9 = E.parent; PROJ = V9.parent; V8E = PROJ / "v8/Experiments"; V7E = PROJ / "v7/Experiments"
ap = argparse.ArgumentParser(); ap.add_argument("--masks-dir", default=str(V9 / "Annotation_Validation/Corrected_Annotation_Masks/masks"))
ap.add_argument("--new-masks-dir", default=str(V9 / "Annotation_Validation/Corrected_Annotation_Masks/masks_new_records")); ap.add_argument("--out", default=str(E / "colab/upload/v9_bundle.zip")); a = ap.parse_args()
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); files = {}
add_tree = lambda src, dst: [files.__setitem__(f"{dst}/{p.relative_to(src)}", p) for p in sorted(Path(src).rglob("*")) if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store"]
add_tree(V8E / "code", "code"); add_tree(E / "code_v9", "code")
files["scripts/run_queue.py"] = V8E / "scripts/run_queue.py"; files["scripts/run_queue_v9.py"] = E / "scripts_v9/run_queue_v9.py"
for s in range(3):
    for k in ("pairing", "meteorite"):
        files[f"splits/{k}_min50_seed{s}.csv"] = V7E / f"splits/{k}_min50_seed{s}.csv"
files["splits/swin_min50.csv"] = PROJ / "reruns/splits/swin_min50.csv"
for p in sorted((E / "splits_v9").glob("*.csv")):
    files[f"splits/{p.name}"] = p
masks = sorted(Path(a.masks_dir).glob("*.png")); newm = sorted(Path(a.new_masks_dir).glob("*.png")) if Path(a.new_masks_dir).is_dir() else []
assert len(masks) >= 7555, f"{a.masks_dir}: {len(masks)} masks, expected 7,555"
for p in masks: files[f"masks_v9/masks/{p.name}"] = p
for p in newm: files[f"masks_v9/masks_new_records/{p.name}"] = p
for p in sorted((V9 / "Independent_Evaluation/new_records_images").iterdir()):
    if p.is_file(): files[f"new_records/{p.name}"] = p
files["new_records_manifest.csv"] = V9 / "Independent_Evaluation/New_Records_Candidates.csv"
files["V9_Protocol.md"] = V9 / "V9_Protocol.md"
if (V9 / "V9_Protocol.sha256").exists(): files["V9_Protocol.sha256"] = V9 / "V9_Protocol.sha256"
note = "" if Path(a.masks_dir).resolve() == (V9 / "Annotation_Validation/Corrected_Annotation_Masks/masks").resolve() else f"TEST BUNDLE: masks from {a.masks_dir}, not the corrected v9 masks\n"
sums = []
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for rel, p in files.items():
        b = p.read_bytes(); z.writestr(f"v9/{rel}", b); sums.append(f"{hashlib.sha256(b).hexdigest()}  {rel}\n")
    z.writestr("v9/SHA256SUMS.txt", "".join(sums))
    if note: z.writestr("v9/TEST_BUNDLE.txt", note)
z = zipfile.ZipFile(out); bad = [l for l in z.read("v9/SHA256SUMS.txt").decode().splitlines() if hashlib.sha256(z.read("v9/" + l.split(None, 1)[1])).hexdigest() != l.split()[0]]
print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(files)} files, masks {len(masks)}, new-record masks {len(newm)}, checksum errors {len(bad)}){' - ' + note.strip() if note else ''}")
