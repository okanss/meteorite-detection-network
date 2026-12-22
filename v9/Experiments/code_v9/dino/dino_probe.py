#!/usr/bin/env python3
"""DINOv2 baseline (V9_Protocol.md, B7): a frozen self-supervised encoder with a linear or one-hidden-layer head.

extract   facebook/dinov2-base (Apache-2.0, Hugging Face), the whole image resized to 224 x 224 (bilinear, as the Swin model),
          ImageNet normalization; feature = [CLS token, mean of the patch tokens] of the last layer (2 x 768). One file for all images.
heads     per split: multinomial logistic regression (L2, C in {0.01, 0.1, 1, 10}, features standardized on the training images) and an
          MLP (768*2 -> 512 -> 32, ReLU, dropout 0.2, AdamW lr 1e-3, weight decay in {1e-4, 1e-2}, 100 epochs, batch 256, seed 42).
          The candidate with the highest type accuracy on the validation images is chosen and written to choice.json, then the test
          images are scored once. Broad-group probabilities = type probabilities summed per group.
Outputs (heads): val_probs.npz, test_probs.npz (image_id, prob, labels, true), choice.json, metrics.json; extract: features.npz, extract_done.json.

    python3 dino/dino_probe.py extract --split-csv splits/pairing_min50_seed0.csv --images-dir <mask444> --out runs/B7_dino_features
    python3 dino/dino_probe.py heads --features runs/B7_dino_features/features.npz --split-csv splits/pairing_min50_seed0.csv --out runs/B7_dino_s1
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(CODE))
import common  # noqa: E402

MODEL = "facebook/dinov2-base"; MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def extract(a):
    import torch
    from PIL import Image
    from transformers import AutoModel
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ids = set()
    for s in a.split_csv.split(","):
        df = common.load_split(s); ids |= set(df.image_id)
    df = common.resolve_paths(pd.DataFrame({"image_id": sorted(ids), "coarse_label": "", "fine_label": "", "split": ""}), a.images_dir)
    if a.limit:
        df = df.head(a.limit)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); m = AutoModel.from_pretrained(MODEL).to(dev).eval()
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1); feats, t0 = [], time.time()
    with torch.inference_mode():
        for i in range(0, len(df), 64):
            xs = []
            for p in df.image_path.iloc[i:i + 64]:
                with Image.open(p) as im:
                    x = torch.from_numpy(np.asarray(im.convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255).permute(2, 0, 1)
                xs.append((x - mean) / std)
            h = m(pixel_values=torch.stack(xs).to(dev)).last_hidden_state.float()
            feats.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).cpu().numpy())
    F = np.concatenate(feats); assert np.isfinite(F).all()
    np.savez_compressed(out / "features.npz", image_id=df.image_id.values, features=F.astype(np.float32))
    common.write_json({"model": MODEL, "images": len(df), "dim": int(F.shape[1]), "seconds": round(time.time() - t0, 1), "environment": common.environment_info()}, out / "extract_done.json")
    print(f"features of {len(df)} images: {F.shape}")


def heads(a):
    import torch
    from sklearn.linear_model import LogisticRegression
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.features, allow_pickle=True); pos = {i: k for k, i in enumerate(z["image_id"])}
    df = common.load_split(a.split_csv); df = df[df.split.isin(["train", "val", "test"]) & df.image_id.isin(pos)]
    labels = sorted(df[df.split == "train"].fine_label.unique()); li = {l: i for i, l in enumerate(labels)}
    P = {s: df[(df.split == s) & df.fine_label.isin(li)] for s in ("train", "val", "test")}
    X = {s: z["features"][[pos[i] for i in P[s].image_id]] for s in P}; y = {s: P[s].fine_label.map(li).values for s in P}
    mu, sd = X["train"].mean(0), X["train"].std(0) + 1e-6; X = {s: (v - mu) / sd for s, v in X.items()}; cands = []
    for C in (0.01, 0.1, 1.0, 10.0):
        m = LogisticRegression(C=C, max_iter=3000).fit(X["train"], y["train"]); cands.append((f"logistic|C={C}", m.predict_proba, None))
    for wd in (1e-4, 1e-2):
        torch.manual_seed(42); net = torch.nn.Sequential(torch.nn.Linear(X["train"].shape[1], 512), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(512, len(labels)))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd); Xt, yt = torch.tensor(X["train"], dtype=torch.float32), torch.tensor(y["train"])
        g = torch.Generator().manual_seed(42)
        for _ in range(100):
            net.train()
            for b in torch.randperm(len(Xt), generator=g).split(256):
                opt.zero_grad(); torch.nn.functional.cross_entropy(net(Xt[b]), yt[b]).backward(); opt.step()
        net.eval(); cands.append((f"mlp|wd={wd}", (lambda n: (lambda x: torch.softmax(n(torch.tensor(x, dtype=torch.float32)), 1).detach().numpy()))(net), None))
    val_acc = [(name, float((f(X["val"]).argmax(1) == y["val"]).mean())) for name, f, _ in cands]
    best = max(range(len(cands)), key=lambda k: (val_acc[k][1], -k)); name, f, _ = cands[best]
    common.write_json({"rule": "type accuracy on the validation images; ties: the earlier candidate", "candidates": dict(val_acc), "chosen": name, "val_accuracy": val_acc[best][1]}, out / "choice.json")
    for s in ("val", "test"):
        np.savez_compressed(out / f"{s}_probs.npz", image_id=P[s].image_id.values, prob=f(X[s]), labels=np.array(labels), true=y[s])
    pt = f(X["test"]); common.write_json({"chosen": name, "test_type_accuracy_image": float((pt.argmax(1) == y["test"]).mean()), "test_images": len(y["test"]), "model": MODEL}, out / "metrics.json")
    print(f"chosen {name} (val {val_acc[best][1]:.3f}); test type accuracy per image {(pt.argmax(1) == y['test']).mean():.3f}")


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract"); e.add_argument("--split-csv", required=True, help="one or more split files (comma-separated); their image lists are united"); e.add_argument("--images-dir", required=True); e.add_argument("--out", required=True); e.add_argument("--limit", type=int, default=0)
    h = sp.add_parser("heads"); h.add_argument("--features", required=True); h.add_argument("--split-csv", required=True); h.add_argument("--out", required=True)
    a = ap.parse_args(); extract(a) if a.cmd == "extract" else heads(a)


if __name__ == "__main__":
    main()
