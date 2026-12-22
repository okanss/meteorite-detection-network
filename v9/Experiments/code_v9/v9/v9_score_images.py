#!/usr/bin/env python3
"""Score any list of images with a trained whole-image Swin checkpoint (run_swin.py --input resize), whatever their labels
(V9_Protocol.md, B9: meteorites classified after March 2026, some of types the model was not trained on). Same preprocessing as
run_swin.py evaluation: RGB, resized to 224 x 224 (bilinear), ImageNet normalization; bfloat16 autocast on a GPU.
Output: an npz with image_id, fine and coarse logits and the label lists of the checkpoint.

    python3 v9/v9_score_images.py --checkpoint runs/B1_swin_s1_seed42/best_model.pth --images-dir <new444> --out runs/B9_.../scores.npz
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

CODE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(CODE))
_s = importlib.util.spec_from_file_location("rs", CODE / "swin/run_swin.py"); rs = importlib.util.module_from_spec(_s); _s.loader.exec_module(rs)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", required=True); ap.add_argument("--images-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fine-to-coarse", default="", help="json {fine: coarse} of the training types (default: from the checkpoint's label lists and the bundle's split)")
    a = ap.parse_args(); out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False); c2i, f2i = dict(ck["coarse2idx"]), dict(ck["fine2idx"])
    rs.AMP = torch.cuda.is_available()      # as run_swin.py --amp
    model = rs.DualHeadSwin(len(c2i), len(f2i), pretrained=False); model.load_state_dict(ck["model_state"]); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); model.to(dev).eval()
    tf = rs.T.Compose([rs.T.ToTensor(), rs.T.Normalize(rs.MEAN, rs.STD)])
    files = sorted(p for p in Path(a.images_dir).iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    fl, cl = [], []
    with torch.no_grad(), rs._autocast(dev):
        for p in files:
            with Image.open(p) as im:
                x = tf(im.convert("RGB").resize((rs.PATCH_SIZE, rs.PATCH_SIZE), Image.BILINEAR)).unsqueeze(0).to(dev)
            c, f = model(x); cl.append(c.float().cpu().numpy()[0]); fl.append(f.float().cpu().numpy()[0])
    i2f = [k for k, _ in sorted(f2i.items(), key=lambda kv: kv[1])]; i2c = [k for k, _ in sorted(c2i.items(), key=lambda kv: kv[1])]
    np.savez_compressed(out, image_id=np.array([p.name for p in files]), fine_logit=np.stack(fl), coarse_logit=np.stack(cl), fine_labels=np.array(i2f), coarse_labels=np.array(i2c))
    (out.parent / "score_done.json").write_text(json.dumps({"checkpoint": str(a.checkpoint), "checkpoint_epoch": ck.get("epoch"), "images": len(files), "device": str(dev)}, indent=1))
    print(f"scored {len(files)} images with {a.checkpoint}")


if __name__ == "__main__":
    main()
