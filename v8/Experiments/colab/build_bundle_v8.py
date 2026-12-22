#!/usr/bin/env python3
"""Builds upload/v8_bundle.zip for V8_Colab.ipynb: a folder v8/ with code/, scripts/, splits/, scale/, masks/ (the v7 label masks,
unchanged), the look-alike pairs, the type descriptions (draft, and the approved file once it exists), the protocol, and SHA256SUMS.txt.

    python3 colab/build_bundle_v8.py        (run from Revision_v8/Experiments)
"""
import hashlib
import zipfile
from pathlib import Path

E = Path(__file__).resolve().parents[1]; V8 = E.parent; MASKS = V8.parent / ("Revision_v7" if (V8.parent / "Revision_v7").exists() else "v7") / "Experiments/annotation_masks_final"   # local folder, or v7/ on GitHub
out = E / "colab/upload/v8_bundle.zip"; out.parent.mkdir(exist_ok=True)
files = {}
for d in ("code", "scripts", "splits"):
    for p in sorted((E / d).rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store":
            files[f"{d}/{p.relative_to(E / d)}"] = p
files["scale/physical_scale.csv"] = E / "scale/physical_scale.csv"
files["masks/annotation_elements.csv"] = MASKS / "annotation_elements.csv"
for p in sorted((MASKS / "masks").iterdir()):
    files[f"masks/masks/{p.name}"] = p
for name in ("lookalike_pairs.csv", "type_descriptions_draft.csv", "type_descriptions.csv"):
    if (E / name).exists():
        files[name] = E / name
files["V8_Protocol.md"] = V8 / "V8_Protocol.md"
sums = []
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for rel, p in files.items():
        b = p.read_bytes(); z.writestr(f"v8/{rel}", b); sums.append(f"{hashlib.sha256(b).hexdigest()}  {rel}\n")
    z.writestr("v8/SHA256SUMS.txt", "".join(sums))
z = zipfile.ZipFile(out); bad = [l for l in z.read("v8/SHA256SUMS.txt").decode().splitlines() if hashlib.sha256(z.read("v8/" + l.split(None, 1)[1])).hexdigest() != l.split()[0]]
print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(files)} files, checksum errors: {len(bad)}); approved descriptions included: {'type_descriptions.csv' in files}")
