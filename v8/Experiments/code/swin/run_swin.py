#!/usr/bin/env python3
"""Patch-based Swin-Tiny: training and evaluation, copied from patch_swin_pipeline.ipynb.

The code reuses these pieces of the notebook unchanged:
- patch extraction;
- PatchDataset, including the 10% random-window swap;
- the dual-head model;
- the optimiser groups, the warm-up + cosine schedule, label smoothing 0.1 and gradient clipping 1.0;
- checkpoint selection on validation fine accuracy (per patch);
- mean and confidence pooling;
- the output files.

What is added:
  --split-csv       a fixed split file, so every run uses the same images;
  --seed            seeds Python, NumPy and PyTorch (the notebook seeded only the split);
  --epochs          one uninterrupted run with one learning-rate schedule (no session restarts);
  --eval-only       score an existing checkpoint (e.g. the reported best_model.pth) without training;
  --input resize    single-image mode: each image is resized to 224 x 224 and classified in one pass
                    (the "patch-based vs single-image" ablation);
  --time-images N   time inference per image (image loading + patching + model), for the speed claim;
  --cache-images    keep decoded images in RAM (same pixels; only faster).

Added for the v7 revision (defaults reproduce the earlier behaviour):
  --alpha A                 weight of the coarse loss (0.3 = original dual head; 0 = flat fine-only; 1 = coarse-only)
  --consistency-weight B    adds B * KL(p_coarse || M p_fine), M = fine-to-coarse taxonomy matrix (hierarchy-constrained)
  --select-on {fine,coarse} validation metric for checkpoint selection (coarse for the coarse-only model)
  --amp                     bfloat16 autocast on CUDA (used for every v7 run, so v7 runs are comparable)
  --resume                  save the full training state after every epoch and continue from it after an interruption
                            (the data order after a resume differs from an uninterrupted run)
  --balance-type B          images of a type are drawn with total probability ~ (images of the type)^B; 1 = natural, 0 = all types equal
  --balance-fall G          inside a type, each fall is drawn with probability ~ (its images)^G; 1 = natural, 0 = all falls equal
                            (both 1 = the original shuffled epochs; otherwise sampling with replacement, same number of steps; the
                            split file must have a group_id column; only training images are used for the weights)
  --aug {orig,thin}         thin = rotation through all angles with mirrored borders, random crop and zoom, stronger colour jitter
  --eval-split val          together with training: only the validation images are scored, the test images are never read
  val_logits.npz / test_logits.npz  image-level mean patch logits and mean patch probabilities (both heads), for
                            calibration, top-k, meteorite-level aggregation and the Swin+VLM fusion analyses

Examples:
  # confirm the reported numbers from the reported checkpoint
  python3 swin/run_swin.py --eval-only --checkpoint best_model.pth --images-dir /content/images --out-dir runs/swin_confirm
  # single-image ablation with the same checkpoint
  python3 swin/run_swin.py --eval-only --checkpoint best_model.pth --input resize --images-dir /content/images --out-dir runs/swin_resize
  # epoch ablation
  python3 swin/run_swin.py --epochs 3 --images-dir /content/images --out-dir runs/swin_e03
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

PATCH_SIZE, PATCH_STRIDE = 224, 112
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
_IMAGE_CACHE: dict[str, np.ndarray] = {}


# --------------------------------------------------------------------------- notebook cell 11 (verbatim logic)
def extract_patch_coords(img_w, img_h, patch_size=PATCH_SIZE, stride=PATCH_STRIDE, max_patches=32, shuffle=False):
    coords = []
    for y in range(0, max(1, img_h - patch_size + 1), stride):
        for x in range(0, max(1, img_w - patch_size + 1), stride):
            coords.append((x, y))
    br = (max(0, img_w - patch_size), max(0, img_h - patch_size))
    if br not in coords:
        coords.append(br)
    if len(coords) > max_patches:
        if shuffle:
            random.shuffle(coords)
        else:
            step = len(coords) / max_patches
            coords = [coords[int(i * step)] for i in range(max_patches)]
    return coords[:max_patches]


def open_rgb(path: str) -> Image.Image:
    if path in _IMAGE_CACHE:
        return Image.fromarray(_IMAGE_CACHE[path])
    with Image.open(path) as img:
        return img.convert("RGB")


def pad_to_patch(img: Image.Image, patch_size=PATCH_SIZE) -> Image.Image:
    w, h = img.size
    if w < patch_size or h < patch_size:
        padded = Image.new("RGB", (max(w, patch_size), max(h, patch_size)), (0, 0, 0))
        padded.paste(img, (0, 0))
        return padded
    return img


def extract_patches_from_image(img, patch_size=PATCH_SIZE, stride=PATCH_STRIDE, max_patches=32, shuffle=False):
    img = pad_to_patch(img, patch_size)
    w, h = img.size
    coords = extract_patch_coords(w, h, patch_size, stride, max_patches, shuffle)
    return [img.crop((x, y, x + patch_size, y + patch_size)) for x, y in coords]


# --------------------------------------------------------------------------- notebook cell 13
class PatchDataset(Dataset):
    def __init__(self, df, transform, c2i, f2i, is_train=True, max_patches=32):
        self.transform, self.is_train, self.max_patches = transform, is_train, max_patches
        self.items = []
        for _, row in df.iterrows():
            if row["image_path"] in _IMAGE_CACHE:
                h, w = _IMAGE_CACHE[row["image_path"]].shape[:2]
            else:
                with Image.open(row["image_path"]) as img:
                    w, h = img.size
            w, h = max(w, PATCH_SIZE), max(h, PATCH_SIZE)
            for coord in extract_patch_coords(w, h, PATCH_SIZE, PATCH_STRIDE, max_patches, shuffle=False):
                self.items.append((row["image_path"], coord, c2i[row["coarse_label"]], f2i[row["fine_label"]], row["image_id"]))
        print(f"  {'Train' if is_train else 'Eval'} dataset: {len(df)} images -> {len(self.items)} patches")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, (x, y), c, f, image_id = self.items[idx]
        img = pad_to_patch(open_rgb(path))
        patch = img.crop((x, y, x + PATCH_SIZE, y + PATCH_SIZE))
        if self.is_train and random.random() < 0.1:
            patch = random.choice(extract_patches_from_image(open_rgb(path), max_patches=self.max_patches, shuffle=True))
        return self.transform(patch), c, f, image_id


class ResizeDataset(Dataset):
    """Single-image mode: the whole image resized to 224 x 224 (bilinear). size > 224 only for training with --aug thin, whose
    random crop then reduces it to 224."""

    def __init__(self, df, transform, c2i, f2i, size=PATCH_SIZE):
        self.size = size
        self.rows = [(r["image_path"], c2i[r["coarse_label"]], f2i[r["fine_label"]], r["image_id"]) for _, r in df.iterrows()]
        self.transform = transform
        print(f"  Resize dataset: {len(self.rows)} images")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, c, f, image_id = self.rows[idx]
        img = open_rgb(path).resize((self.size, self.size), Image.BILINEAR)
        return self.transform(img), c, f, image_id


# --------------------------------------------------------------------------- v7 improvement steps 2 and 3
def balanced_item_weights(train_df, item_image_ids, beta, gamma):
    """Sampling weight of every training item (a patch, or a whole image).
    P(type t) ~ n_t^beta; P(fall g | t) ~ n_tg^gamma; images of one fall and type are equal; items of one image are equal."""
    d = train_df[["image_id", "fine_label", "group_id"]]
    n_t = d.groupby("fine_label").size()
    n_tg = d.groupby(["fine_label", "group_id"]).size()
    p_t = n_t.astype(float) ** beta
    p_t /= p_t.sum()
    g = n_tg.astype(float) ** gamma
    p_g = g / g.groupby(level=0).transform("sum")
    w_img = {r.image_id: p_t[r.fine_label] * p_g[(r.fine_label, r.group_id)] / n_tg[(r.fine_label, r.group_id)]
             for r in d.itertuples(index=False)}
    items = pd.Series(item_image_ids)
    per_image = items.value_counts()
    w = np.array([w_img[i] / per_image[i] for i in item_image_ids], dtype=np.float64)
    return w / w.sum(), w_img


def thin_section_augmentation(size):
    """A thin section has no up or down and its colours depend on lamp, camera and stage angle."""
    pad = int(math.ceil(size * (math.sqrt(2) - 1) / 2)) + 1
    return T.Compose([T.Pad(pad, padding_mode="reflect"), T.RandomRotation(180, interpolation=T.InterpolationMode.BILINEAR),
                      T.CenterCrop(size), T.RandomResizedCrop(PATCH_SIZE, scale=(0.5, 1.0), ratio=(0.85, 1.18)),
                      T.RandomHorizontalFlip(), T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.03),
                      T.RandomGrayscale(0.1), T.ToTensor(), T.Normalize(MEAN, STD)])


# --------------------------------------------------------------------------- notebook cell 16
class DualHeadSwin(nn.Module):
    def __init__(self, num_coarse, num_fine, backbone="swin_tiny_patch4_window7_224", pretrained=True,
                 drop_rate=0.2, alpha=0.3, consistency=0.0, fine_to_coarse=None):
        super().__init__()
        import timm
        self.alpha = alpha
        self.consistency = consistency
        M = torch.zeros(num_coarse, num_fine)
        if fine_to_coarse is not None:
            for fi, ci in fine_to_coarse.items():
                M[ci, fi] = 1.0
        self.register_buffer("M", M, persistent=False)
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        d = self.backbone.num_features
        self.shared_proj = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop_rate))
        self.coarse_head = nn.Linear(d, num_coarse)
        self.fine_head = nn.Linear(d, num_fine)

    def forward(self, x):
        f = self.shared_proj(self.backbone(x))
        return self.coarse_head(f), self.fine_head(f)

    def compute_loss(self, cl, fl, c, f, criterion):
        lc, lf = criterion(cl, c), criterion(fl, f)
        loss = self.alpha * lc + (1 - self.alpha) * lf
        if self.consistency > 0:
            pc = F.softmax(cl.float(), dim=1)
            q = (F.softmax(fl.float(), dim=1) @ self.M.t()).clamp_min(1e-8)  # fine probabilities summed per group
            kl = (pc * (pc.clamp_min(1e-8).log() - q.log())).sum(1).mean()
            loss = loss + self.consistency * kl
        return loss, lc, lf


# --------------------------------------------------------------------------- notebook cell 19
AMP = False


def _autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if (AMP and device.type == "cuda") else torch.autocast("cpu", enabled=False)


def run_epoch(loader, model, optimizer, scheduler, criterion, is_train, device):
    model.train() if is_train else model.eval()
    total_loss = cc = fc = n = 0
    with (torch.enable_grad() if is_train else torch.no_grad()):
        for x, c, f, _ in loader:
            x, c, f = x.to(device, non_blocking=True), c.to(device), f.to(device)
            with _autocast(device):
                cl, fl = model(x)
            cl, fl = cl.float(), fl.float()
            loss, _, _ = model.compute_loss(cl, fl, c, f, criterion)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
            bs = x.size(0)
            total_loss += loss.item() * bs
            cc += (cl.argmax(1) == c).sum().item()
            fc += (fl.argmax(1) == f).sum().item()
            n += bs
    return {"loss": total_loss / n, "coarse_acc": cc / n, "fine_acc": fc / n}


# --------------------------------------------------------------------------- notebook cell 23
def aggregate_mean(logits):
    return logits.mean(0).argmax().item()


def aggregate_confidence(logits):
    probs = F.softmax(logits, dim=1)
    conf = probs.max(1).values.unsqueeze(1)
    return (probs * conf).sum(0).argmax().item()


def collect_logits(loader, model, device):
    c_log, f_log, true_c, true_f, patch_rows = defaultdict(list), defaultdict(list), {}, {}, []
    with torch.no_grad():
        for x, c, f, ids in loader:
            with _autocast(device):
                cl, fl = model(x.to(device))
            cl, fl = cl.float().cpu(), fl.float().cpu()
            for i, img_id in enumerate(ids):
                c_log[img_id].append(cl[i]); f_log[img_id].append(fl[i])
                true_c[img_id] = c[i].item(); true_f[img_id] = f[i].item()
                patch_rows.append({"image_id": img_id, "patch_pred_coarse": cl[i].argmax().item(),
                                   "patch_pred_fine": fl[i].argmax().item(),
                                   "true_coarse": c[i].item(), "true_fine": f[i].item()})
    return ({k: torch.stack(v) for k, v in c_log.items()}, {k: torch.stack(v) for k, v in f_log.items()},
            true_c, true_f, patch_rows)


def notebook_metrics(true, pred, prefix):
    """Same four numbers as the notebook's evaluation_metrics.csv."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    return {f"{prefix}_accuracy": round(accuracy_score(true, pred), 4),
            f"{prefix}_macro_f1": round(f1_score(true, pred, average="macro", zero_division=0), 4),
            f"{prefix}_macro_pre": round(precision_score(true, pred, average="macro", zero_division=0), 4),
            f"{prefix}_macro_rec": round(recall_score(true, pred, average="macro", zero_division=0), 4)}


# --------------------------------------------------------------------------- timing
def time_inference(model, df, device, eval_tf, input_mode, max_patches, n_images, warmup=5):
    """Wall time per image: open + (patch or resize) + transform + forward + pooling."""
    rows = df.head(n_images + warmup)
    times = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), _autocast(device):
        for k, (_, r) in enumerate(rows.iterrows()):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with Image.open(r["image_path"]) as img:
                img = img.convert("RGB")
            if input_mode == "patch":
                patches = extract_patches_from_image(img, max_patches=max_patches)
            else:
                patches = [img.resize((PATCH_SIZE, PATCH_SIZE), Image.BILINEAR)]
            x = torch.stack([eval_tf(p) for p in patches]).to(device)
            cl, fl = model(x)
            _ = cl.mean(0).argmax().item(), fl.mean(0).argmax().item()
            if device.type == "cuda":
                torch.cuda.synchronize()
            if k >= warmup:
                times.append((time.perf_counter() - t0) * 1000)
    ts = sorted(times)
    return {"timed_images": len(times), "warmup_images": warmup, "ms_per_image_median": round(statistics.median(times), 1),
            "ms_per_image_mean": round(statistics.fmean(times), 1), "ms_per_image_p95": round(ts[int(0.95 * (len(ts) - 1))], 1),
            "images_per_second": round(1000.0 / statistics.fmean(times), 2), "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
            "precision": "bfloat16 autocast" if (AMP and device.type == "cuda") else "float32",
            "parameters_total": sum(p.numel() for p in model.parameters()),
            "note": "one image at a time (batch = patches of one image); includes JPEG decoding, patching, both heads; "
                    "synchronised GPU timing after warm-up"}


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-csv", default=str(common.SPLITS_DIR / "swin_min50.csv"))
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=9)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-patches", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--input", choices=["patch", "resize"], default="patch")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--checkpoint", default=None, help="checkpoint to evaluate (with --eval-only)")
    ap.add_argument("--eval-split", choices=["test", "val"], default="test",
                    help="split to score (val: for choosing a model combination without touching the test images)")
    ap.add_argument("--time-images", type=int, default=0, help="time inference on this many test images (0 = skip)")
    ap.add_argument("--num-workers", type=int, default=common.default_num_workers())
    ap.add_argument("--cache-images", action="store_true", help="decode all images into RAM once (needs ~2 MB per image)")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="for code tests only")
    ap.add_argument("--limit-per-split", type=int, default=0, help="for code tests only")
    ap.add_argument("--alpha", type=float, default=0.3, help="coarse-loss weight (0 = flat, 1 = coarse-only)")
    ap.add_argument("--consistency-weight", type=float, default=0.0)
    ap.add_argument("--select-on", choices=["fine", "coarse"], default="fine")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--no-val-logits", action="store_true", help="skip scoring the validation split after training")
    ap.add_argument("--resume", action="store_true", help="save last.pth every epoch and continue from it if present")
    ap.add_argument("--balance-type", type=float, default=1.0)
    ap.add_argument("--balance-fall", type=float, default=1.0)
    ap.add_argument("--aug", choices=["orig", "thin"], default="orig")
    args = ap.parse_args()
    global AMP
    AMP = args.amp
    if args.eval_only and not args.checkpoint:
        ap.error("--eval-only needs --checkpoint")

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    common.set_seed(args.seed)
    timer = common.Timer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = common.resolve_paths(common.load_split(args.split_csv), args.images_dir, args.allow_missing)
    if args.limit_per_split:
        df = df.groupby("split", group_keys=False).head(args.limit_per_split).reset_index(drop=True)
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    print(f"split {Path(args.split_csv).name}: " + ", ".join(f"{k} {len(v)}" for k, v in parts.items()) + f"; device {device}")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False) if args.checkpoint else None
    if ckpt is not None and isinstance(ckpt, dict) and "fine2idx" in ckpt:
        c2i, f2i = dict(ckpt["coarse2idx"]), dict(ckpt["fine2idx"])
        unknown = sorted(set(df["fine_label"]) - set(f2i))
        if unknown:
            raise ValueError(f"split has types the checkpoint does not know: {unknown[:5]}")
    else:
        c2i = {l: i for i, l in enumerate(sorted(df["coarse_label"].unique()))}
        f2i = {l: i for i, l in enumerate(sorted(df["fine_label"].unique()))}
    i2c, i2f = {i: l for l, i in c2i.items()}, {i: l for l, i in f2i.items()}

    if args.cache_images:
        for p in df["image_path"]:
            with Image.open(p) as img:
                _IMAGE_CACHE[p] = np.asarray(img.convert("RGB"))
        print(f"cached {len(_IMAGE_CACHE)} images ({sum(a.nbytes for a in _IMAGE_CACHE.values()) / 1e9:.1f} GB)")

    train_tf = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                          T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1), T.RandomRotation(15),
                          T.ToTensor(), T.Normalize(MEAN, STD)])
    eval_tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    train_size = PATCH_SIZE
    if args.aug == "thin":
        train_size = 320 if args.input == "resize" else PATCH_SIZE
        train_tf = thin_section_augmentation(train_size)

    def make_ds(part, tf, is_train):
        if args.input == "patch":
            return PatchDataset(parts[part], tf, c2i, f2i, is_train=is_train, max_patches=args.max_patches)
        return ResizeDataset(parts[part], tf, c2i, f2i, size=train_size if is_train else PATCH_SIZE)

    f2c_idx = {f2i[f]: c2i[c] for f, c in df[["fine_label", "coarse_label"]].drop_duplicates().itertuples(index=False)}
    model = DualHeadSwin(len(c2i), len(f2i), pretrained=not args.no_pretrained and not args.eval_only,
                         alpha=args.alpha, consistency=args.consistency_weight, fine_to_coarse=f2c_idx).to(device)
    history, best_epoch, best_val = [], None, None

    trained_before = args.resume and (out / "training_done").exists() and (out / "best_model.pth").exists()
    if trained_before:
        print("training already finished in an earlier session: scoring only")
        ckpt = torch.load(out / "best_model.pth", map_location="cpu", weights_only=False)
    if not args.eval_only and not trained_before:
        train_ds, val_ds = make_ds("train", train_tf, True), make_ds("val", eval_tf, False)
        sampler = None
        if args.balance_type != 1 or args.balance_fall != 1:
            item_ids = [it[-1] for it in (train_ds.items if args.input == "patch" else train_ds.rows)]
            w, w_img = balanced_item_weights(parts["train"], item_ids, args.balance_type, args.balance_fall)
            sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w), num_samples=len(train_ds), replacement=True)
            wi = np.array(list(w_img.values()))
            print(f"balanced sampling: type power {args.balance_type}, fall power {args.balance_fall}; effective images "
                  f"{wi.sum() ** 2 / (wi ** 2).sum():.0f} of {len(wi)}; most-drawn image {wi.max() / wi.mean():.1f} x the mean")
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler, num_workers=args.num_workers,
                                  pin_memory=device.type == "cuda", drop_last=len(train_ds) > args.batch_size,
                                  persistent_workers=args.num_workers > 0)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        head_params = list(model.shared_proj.parameters()) + list(model.coarse_head.parameters()) + list(model.fine_head.parameters())
        optimizer = torch.optim.AdamW([{"params": list(model.backbone.parameters()), "lr": args.lr * 0.1},
                                       {"params": head_params, "lr": args.lr}], weight_decay=args.weight_decay)
        total_steps = args.epochs * len(train_loader)
        warmup_steps = min(500, total_steps // 10)

        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        print(f"{total_steps} steps ({len(train_loader)} per epoch), {warmup_steps} warm-up steps")
        best_val = 0.0
        start_epoch = 1
        last_path = out / "last.pth"
        if args.resume and last_path.exists():
            last = torch.load(last_path, map_location="cpu", weights_only=False)
            model.load_state_dict(last["model_state"]); optimizer.load_state_dict(last["optimizer_state"])
            scheduler.load_state_dict(last["scheduler_state"])
            history, best_val, best_epoch = last["history"], last["best_val"], last["best_epoch"]
            start_epoch = last["epoch"] + 1
            torch.set_rng_state(last["torch_rng"]); np.random.set_state(last["numpy_rng"]); random.setstate(last["python_rng"])
            if torch.cuda.is_available() and last.get("cuda_rng") is not None:
                torch.cuda.set_rng_state_all(last["cuda_rng"])
            print(f"resuming after epoch {last['epoch']} (best val {best_val} at epoch {best_epoch})")
        for epoch in range(start_epoch, args.epochs + 1):
            t0 = time.time()
            tr = run_epoch(train_loader, model, optimizer, scheduler, criterion, True, device)
            va = run_epoch(val_loader, model, optimizer, scheduler, criterion, False, device)
            row = {"epoch": epoch, "train_loss": round(tr["loss"], 4), "train_fine_acc": round(tr["fine_acc"], 4),
                   "train_coarse_acc": round(tr["coarse_acc"], 4), "val_loss": round(va["loss"], 4),
                   "val_fine_acc": round(va["fine_acc"], 4), "val_coarse_acc": round(va["coarse_acc"], 4),
                   "lr": round(optimizer.param_groups[1]["lr"], 8), "seconds": round(time.time() - t0, 1)}
            history.append(row)
            print(f"epoch {epoch}/{args.epochs}  val fine {row['val_fine_acc']:.3f}  val coarse {row['val_coarse_acc']:.3f}  ({row['seconds']} s)")
            sel = va["fine_acc"] if args.select_on == "fine" else va["coarse_acc"]
            if sel > best_val:
                best_val, best_epoch = sel, epoch
                torch.save({"epoch": epoch, "model_state": model.state_dict(), "val_fine_acc": best_val,
                            "coarse2idx": c2i, "fine2idx": f2i, "seed": args.seed, "input": args.input},
                           out / "best_model.pth")
            if args.resume:  # state after this epoch, so an interrupted run can continue (written atomically)
                torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                            "scheduler_state": scheduler.state_dict(), "history": history, "best_val": best_val,
                            "best_epoch": best_epoch, "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
                            "python_rng": random.getstate(),
                            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
                           out / "last.pth.tmp")
                (out / "last.pth.tmp").replace(last_path)
        pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
        timer.mark("training")
        (out / "training_done").write_text("ok")
        if last_path.exists():
            last_path.unlink()  # training finished; best_model.pth is what is evaluated
        ckpt = torch.load(out / "best_model.pth", map_location="cpu", weights_only=False)

    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    if isinstance(ckpt, dict):
        best_epoch = ckpt.get("epoch", best_epoch)
        best_val = ckpt.get("val_fine_acc", best_val)
    print(f"evaluating checkpoint from epoch {best_epoch} (val {args.select_on} acc {best_val})")

    def save_logits(split_name, c_log, f_log, true_c, true_f):
        ids_ = list(true_f.keys())
        np.savez_compressed(
            out / f"{split_name}_logits.npz", image_id=np.array(ids_),
            fine_logit_mean=np.stack([f_log[i].mean(0).numpy() for i in ids_]),
            fine_prob_mean=np.stack([F.softmax(f_log[i], 1).mean(0).numpy() for i in ids_]),
            coarse_logit_mean=np.stack([c_log[i].mean(0).numpy() for i in ids_]),
            coarse_prob_mean=np.stack([F.softmax(c_log[i], 1).mean(0).numpy() for i in ids_]),
            n_patches=np.array([len(f_log[i]) for i in ids_]),
            true_fine=np.array([true_f[i] for i in ids_]), true_coarse=np.array([true_c[i] for i in ids_]),
            fine_labels=np.array([i2f[k] for k in range(len(i2f))]), coarse_labels=np.array([i2c[k] for k in range(len(i2c))]))

    if not args.no_val_logits and args.eval_split != "val" and len(parts["val"]):
        vl = DataLoader(make_ds("val", eval_tf, False), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        save_logits("val", *collect_logits(vl, model, device)[:4])
        timer.mark("val_scoring")

    print(f"scoring split: {args.eval_split} ({len(parts[args.eval_split])} images)")
    test_loader = DataLoader(make_ds(args.eval_split, eval_tf, False), batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers)
    c_log, f_log, true_c, true_f, patch_rows = collect_logits(test_loader, model, device)
    save_logits(args.eval_split, c_log, f_log, true_c, true_f)
    ids = list(true_f.keys())
    tf_, tc_ = [true_f[i] for i in ids], [true_c[i] for i in ids]
    pf_mean = [aggregate_mean(f_log[i]) for i in ids]
    pf_conf = [aggregate_confidence(f_log[i]) for i in ids]
    pc_mean = [aggregate_mean(c_log[i]) for i in ids]
    timer.mark("test")

    results = {}
    results.update(notebook_metrics(tf_, pf_mean, "fine_mean"))
    results.update(notebook_metrics(tf_, pf_conf, "fine_conf"))
    results.update(notebook_metrics(tc_, pc_mean, "coarse_mean"))
    pd.DataFrame([results]).to_csv(out / "evaluation_metrics.csv", index=False)

    lab = lambda m, xs: [m[x] for x in xs]  # noqa: E731
    pd.DataFrame({
        "image_id": ids, "true_fine_idx": tf_, "true_fine_label": lab(i2f, tf_),
        "true_coarse_idx": tc_, "true_coarse_label": lab(i2c, tc_),
        "pred_fine_mean_idx": pf_mean, "pred_fine_mean_label": lab(i2f, pf_mean),
        "pred_fine_conf_idx": pf_conf, "pred_fine_conf_label": lab(i2f, pf_conf),
        "pred_coarse_mean_idx": pc_mean, "pred_coarse_mean_label": lab(i2c, pc_mean),
        "fine_mean_correct": [a == b for a, b in zip(tf_, pf_mean)],
        "fine_conf_correct": [a == b for a, b in zip(tf_, pf_conf)],
        "coarse_mean_correct": [a == b for a, b in zip(tc_, pc_mean)],
    }).to_csv(out / "image_level_predictions.csv", index=False)
    pd.DataFrame(patch_rows).to_csv(out / "patch_level_predictions.csv", index=False)
    common.standard_predictions(ids, true_coarse_label=lab(i2c, tc_), pred_coarse_label=lab(i2c, pc_mean),
                                true_fine_label=lab(i2f, tf_), pred_fine_label=lab(i2f, pf_mean)).to_csv(out / f"{args.eval_split}_predictions.csv", index=False)
    common.per_class_table(lab(i2f, tf_), lab(i2f, pf_mean)).to_csv(out / "per_class_fine.csv", index=False)
    common.per_class_table(lab(i2c, tc_), lab(i2c, pc_mean)).to_csv(out / "per_class_coarse.csv", index=False)

    metrics = {"checkpoint_epoch": best_epoch, "checkpoint_val_fine_acc": best_val, "checkpoint_selected_on": args.select_on,
               **common.classification_metrics(lab(i2c, tc_), lab(i2c, pc_mean), prefix=f"{args.eval_split}_coarse_"),
               **common.classification_metrics(lab(i2f, tf_), lab(i2f, pf_mean), prefix=f"{args.eval_split}_fine_"),
               "notebook_metrics": results}
    if args.time_images:
        metrics["timing"] = time_inference(model, parts["test"], device, eval_tf, args.input, args.max_patches, args.time_images)
        timer.mark("timing")
    common.write_json(metrics, out / "metrics.json")
    common.write_json({
        "script": "swin/run_swin.py", "args": vars(args), "split_file": Path(args.split_csv).name,
        "split_sha256": common.file_sha256(args.split_csv),
        "split_counts": {k: len(v) for k, v in parts.items()}, "num_coarse": len(c2i), "num_fine": len(f2i),
        "environment": common.environment_info(), "seconds": timer.marks, "metrics": metrics,
    }, out / "manifest.json")
    print("notebook metrics:", results)
    if "timing" in metrics:
        print("timing:", metrics["timing"])


if __name__ == "__main__":
    main()
