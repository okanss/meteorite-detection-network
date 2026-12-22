#!/usr/bin/env python3
"""DenseNet121 baseline on the reported Swin split (4,129 train / 885 val / 885 test).

Two recipes; both copy an existing notebook exactly, except that the split comes from a split file:

  --recipe flat      (default) Antarctic_DenseNet121_Colab.ipynb. This is the recipe v4 Methods describes.
                     It trains one model per task (--task coarse or --task fine).
                     Settings: torchvision DenseNet121 (IMAGENET1K_V1), linear head, unweighted cross-entropy,
                     AdamW lr 1e-3 and weight decay 1e-4, cosine annealing per epoch, batch 32, 64 epochs, seed 42,
                     resize to 224 x 224, horizontal flip, rotation 10 degrees, colour jitter 0.15 / 0.15 / 0.1.
  --recipe dualhead  The DenseNet mode of low_samples_training.ipynb, i.e. the run behind v4's current numbers.
                     It trains one model with a coarse head and a fine head (loss 0.3 coarse + 0.7 fine).
                     Settings: timm DenseNet121, AdamW lr 1e-5 for the backbone and 1e-4 for the heads,
                     weight decay 1e-5, 100-step warm-up then cosine, label smoothing 0.1, gradient clipping 1.0.

The best epoch is chosen on the validation split (fine accuracy for dualhead) and scored once on the test split.

Example:
    python3 densenet/train_densenet.py --images-dir /content/images --out-dir runs/densenet_flat_fine --task fine
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


# --------------------------------------------------------------------------- data
class FlatDataset(Dataset):
    """Antarctic_DenseNet121_Colab.ipynb: transforms include Resize((224, 224))."""

    def __init__(self, df, label_col, label2idx, transform):
        self.paths = df["image_path"].tolist()
        self.ids = df["image_id"].tolist()
        self.y = [label2idx[v] for v in df[label_col]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as img:
            x = self.transform(img.convert("RGB"))
        return x, self.y[i], i


class DualDataset(Dataset):
    """low_samples_training.ipynb, ImageDataset: resize to 224 with PIL bilinear, then the transform."""

    def __init__(self, df, c2i, f2i, transform, size=224):
        self.paths = df["image_path"].tolist()
        self.c = [c2i[v] for v in df["coarse_label"]]
        self.f = [f2i[v] for v in df["fine_label"]]
        self.transform, self.size = transform, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as img:
            img = img.convert("RGB")
            if img.size != (self.size, self.size):
                img = img.resize((self.size, self.size), Image.BILINEAR)
            return self.transform(img), self.c[i], self.f[i], i


# --------------------------------------------------------------------------- models
def build_flat_model(n_classes: int, pretrained: bool) -> nn.Module:
    from torchvision.models import densenet121, DenseNet121_Weights
    model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier = nn.Linear(model.classifier.in_features, n_classes)
    return model


class DualHeadDenseNet(nn.Module):
    """low_samples_training.ipynb, cell 18."""

    def __init__(self, num_coarse, num_fine, pretrained=True, alpha=0.3):
        super().__init__()
        import timm
        self.alpha = alpha
        self.backbone = timm.create_model("densenet121", pretrained=pretrained, num_classes=0)
        d = self.backbone.num_features
        self.shared_proj = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.2))
        self.coarse_head = nn.Linear(d, num_coarse)
        self.fine_head = nn.Linear(d, num_fine)

    def forward(self, x):
        f = self.shared_proj(self.backbone(x))
        return self.coarse_head(f), self.fine_head(f)


# --------------------------------------------------------------------------- recipes
def run_flat(args, df, device, out: Path, timer) -> dict:
    col = "coarse_label" if args.task == "coarse" else "fine_label"
    labels = sorted(df[col].unique())
    l2i = {l: i for i, l in enumerate(labels)}
    size = 224
    train_tf = T.Compose([T.Resize((size, size)), T.RandomHorizontalFlip(p=0.5), T.RandomRotation(10),
                          T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                          T.ToTensor(), T.Normalize(MEAN, STD)])
    eval_tf = T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(FlatDataset(parts["train"], col, l2i, train_tf), shuffle=True, **kw)
    val_loader = DataLoader(FlatDataset(parts["val"], col, l2i, eval_tf), shuffle=False, **kw)
    test_loader = DataLoader(FlatDataset(parts["test"], col, l2i, eval_tf), shuffle=False, **kw)

    model = build_flat_model(len(labels), not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    best_acc, best_state, best_epoch, history = -1.0, None, 0, []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tl = tc = tn = 0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tl += loss.item() * y.size(0); tc += (logits.argmax(1) == y).sum().item(); tn += y.size(0)
        model.eval()
        vl = vc = vn = 0
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                vl += criterion(logits, y).item() * y.size(0); vc += (logits.argmax(1) == y).sum().item(); vn += y.size(0)
        scheduler.step()
        row = dict(epoch=epoch, train_loss=tl / tn, train_acc=tc / tn, val_loss=vl / vn, val_acc=vc / vn,
                   lr=optimizer.param_groups[0]["lr"], seconds=round(time.time() - t0, 1))
        history.append(row)
        print(f"epoch {epoch}/{args.epochs}  train_acc {row['train_acc']:.3f}  val_acc {row['val_acc']:.3f}")
        if row["val_acc"] > best_acc:
            best_acc, best_epoch = row["val_acc"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    timer.mark("training")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    model.load_state_dict(best_state)
    if args.save_checkpoint:
        torch.save({"epoch": best_epoch, "model_state": best_state, "labels": labels}, out / "best_model.pth")

    model.eval()

    def logits_of(loader):
        outs = []
        with torch.no_grad():
            for x, _, _ in loader:
                outs.append(model(x.to(device)).float().cpu())
        return torch.cat(outs).numpy() if outs else np.zeros((0, len(labels)))

    # v7: image-level logits and probabilities of the validation and test splits
    for split_name, loader in (("val", val_loader), ("test", test_loader)):
        lg = logits_of(loader)
        e = np.exp(lg - lg.max(1, keepdims=True))
        np.savez_compressed(out / f"{split_name}_logits.npz", image_id=parts[split_name]["image_id"].to_numpy(),
                            logits=lg, probs=e / e.sum(1, keepdims=True), labels=np.array(labels),
                            true=parts[split_name][col].map(l2i).to_numpy())
        if split_name == "test":
            preds = lg.argmax(1).tolist()
    test = parts["test"]
    y_true = test[col].tolist()
    y_pred = [labels[i] for i in preds]
    timer.mark("test")
    common.standard_predictions(test["image_id"], **{f"true_{args.task}_label": y_true,
                                                     f"pred_{args.task}_label": y_pred}).to_csv(out / "test_predictions.csv", index=False)
    common.per_class_table(y_true, y_pred).to_csv(out / f"per_class_{args.task}.csv", index=False)
    return {"best_epoch": best_epoch, "best_val_acc": round(best_acc, 4),
            **common.classification_metrics(y_true, y_pred, prefix=f"test_{args.task}_")}


def run_dualhead(args, df, device, out: Path, timer) -> dict:
    coarse = sorted(df["coarse_label"].unique()); fine = sorted(df["fine_label"].unique())
    c2i = {l: i for i, l in enumerate(coarse)}; f2i = {l: i for i, l in enumerate(fine)}
    train_tf = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                          T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1), T.RandomRotation(15),
                          T.ToTensor(), T.Normalize(MEAN, STD)])
    eval_tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers)
    train_ds = DualDataset(parts["train"], c2i, f2i, train_tf)
    train_loader = DataLoader(train_ds, shuffle=True, pin_memory=device.type == "cuda",
                              drop_last=len(train_ds) > args.batch_size, **kw)
    val_loader = DataLoader(DualDataset(parts["val"], c2i, f2i, eval_tf), shuffle=False, **kw)
    test_loader = DataLoader(DualDataset(parts["test"], c2i, f2i, eval_tf), shuffle=False, **kw)

    model = DualHeadDenseNet(len(coarse), len(fine), pretrained=not args.no_pretrained).to(device)
    lr = 1e-4
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if "backbone" in n], "lr": lr * 0.1},
        {"params": [p for n, p in model.named_parameters() if "backbone" not in n], "lr": lr},
    ], weight_decay=1e-5)
    total = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, s / 100) if s < 100 else 0.5 * (1 + math.cos(math.pi * (s - 100) / max(1, total - 100))))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    def epoch_pass(loader, train):
        model.train() if train else model.eval()
        tot = cc = fc = n = 0
        with torch.set_grad_enabled(train):
            for x, c, f, _ in loader:
                x, c, f = x.to(device), c.to(device), f.to(device)
                cl, fl = model(x)
                loss = model.alpha * criterion(cl, c) + (1 - model.alpha) * criterion(fl, f)
                if train:
                    optimizer.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step(); scheduler.step()
                tot += loss.item() * x.size(0); cc += (cl.argmax(1) == c).sum().item()
                fc += (fl.argmax(1) == f).sum().item(); n += x.size(0)
        return tot / n, cc / n, fc / n

    best, best_state, best_epoch, history = -1.0, None, 0, []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tl, tcc, tfc = epoch_pass(train_loader, True)
        vl, vcc, vfc = epoch_pass(val_loader, False)
        history.append(dict(epoch=epoch, train_loss=tl, train_c_acc=tcc, train_f_acc=tfc, val_loss=vl,
                            val_c_acc=vcc, val_f_acc=vfc, seconds=round(time.time() - t0, 1)))
        print(f"epoch {epoch}/{args.epochs}  val coarse {vcc:.3f}  val fine {vfc:.3f}")
        if vfc > best:
            best, best_epoch = vfc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    timer.mark("training")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    model.load_state_dict(best_state)
    if args.save_checkpoint:
        torch.save({"epoch": best_epoch, "model_state": best_state, "coarse2idx": c2i, "fine2idx": f2i}, out / "best_model.pth")

    model.eval()
    cp, fp = [], []
    with torch.no_grad():
        for x, _, _, _ in test_loader:
            cl, fl = model(x.to(device))
            cp.extend(cl.argmax(1).cpu().tolist()); fp.extend(fl.argmax(1).cpu().tolist())
    test = parts["test"]
    yc, yf = test["coarse_label"].tolist(), test["fine_label"].tolist()
    pc, pf = [coarse[i] for i in cp], [fine[i] for i in fp]
    timer.mark("test")
    common.standard_predictions(test["image_id"], true_coarse_label=yc, pred_coarse_label=pc,
                                true_fine_label=yf, pred_fine_label=pf).to_csv(out / "test_predictions.csv", index=False)
    common.per_class_table(yc, pc).to_csv(out / "per_class_coarse.csv", index=False)
    common.per_class_table(yf, pf).to_csv(out / "per_class_fine.csv", index=False)
    return {"best_epoch": best_epoch, "best_val_fine_acc": round(best, 4),
            **common.classification_metrics(yc, pc, prefix="test_coarse_"),
            **common.classification_metrics(yf, pf, prefix="test_fine_")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-csv", default=str(common.SPLITS_DIR / "swin_min50.csv"))
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--recipe", choices=["flat", "dualhead"], default="flat")
    ap.add_argument("--task", choices=["coarse", "fine"], default="fine", help="flat recipe only")
    ap.add_argument("--epochs", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=common.default_num_workers())
    ap.add_argument("--no-save-checkpoint", dest="save_checkpoint", action="store_false")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="for code tests only")
    ap.add_argument("--limit-per-split", type=int, default=0, help="for code tests only")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    common.set_seed(args.seed)
    timer = common.Timer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = common.resolve_paths(common.load_split(args.split_csv), args.images_dir, args.allow_missing)
    if args.limit_per_split:
        df = df.groupby("split", group_keys=False).head(args.limit_per_split).reset_index(drop=True)
    counts = df["split"].value_counts().to_dict()
    print(f"split {Path(args.split_csv).name}: {counts}; recipe {args.recipe}; device {device}")

    metrics = run_flat(args, df, device, out, timer) if args.recipe == "flat" else run_dualhead(args, df, device, out, timer)
    common.write_json(metrics, out / "metrics.json")
    common.write_json({
        "script": "densenet/train_densenet.py", "args": vars(args), "split_file": Path(args.split_csv).name,
        "split_sha256": common.file_sha256(args.split_csv), "split_counts": counts,
        "environment": common.environment_info(), "seconds": timer.marks, "metrics": metrics,
    }, out / "manifest.json")
    print({k: v for k, v in metrics.items() if "accuracy" in k or k.endswith("macro_f1") or "weighted" in k})


if __name__ == "__main__":
    main()
