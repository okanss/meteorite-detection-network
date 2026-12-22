#!/usr/bin/env python3
"""Quantitative explainability for the patch Swin models on held-out falls (brief section 10).

For each selected test image and each model, the script explains the FINE and the COARSE prediction with
KernelSHAP over superpixels, using exactly the model's inference pipeline (224-px patches at native resolution,
stride 112, <= 32 patches, mean of the patch logits). It then measures:
  - annotation attribution share and enrichment: share of positive attribution that falls on annotation
    segments, divided by the share of image area they cover;
  - attribution concentration: share of |attribution| in the top 10 % of segments, and the Gini coefficient;
  - deletion and insertion curves (probability of the explained class as the most/least important segments are
    removed/added, 10 steps), their areas (AUC), and the same with random segment orders (3 repeats) as control.

Segments: SLIC (scikit-image; 50 segments, compactness 10, on a copy <= 1,024 px long), computed on the ORIGINAL
image so both models are explained on the same segments. Every connected annotation region (from the annotation
masks) is made a segment of its own. A segment is 'removed' by filling it with the image's median colour (the
same fill as the masked images).
KernelSHAP: all-in and all-out coalitions (exact) plus N random coalitions drawn in proportion to the Shapley kernel
(size k with probability proportional to (M-1)/(k(M-k)), then a uniform subset of that size); least squares with
uniform weights (the kernel is already in the sampling) and the efficiency constraint
(sum of attributions = f(all) - f(none)).

Image selection (deterministic, seed): test images of the split, stratified by true coarse group, correctness of
the original-image model, confidence (above/below the median) and illumination; round-robin over strata until N.

    python3 explain/shap_eval.py --split-csv splits/pairing_min50_seed0.csv --images-dir /content/images \
        --masked-dir /content/variants/mask_all --masks-dir masks/masks \
        --model orig=RUNS/S_E2_orig_B0:/content/images --model masked=RUNS/S_E5_masked_B0:/content/variants/mask_all \
        --out-dir RUNS/X_shap --n-images 100 --n-samples 400
Outputs: shap_per_image.csv (one row per image x model x head), shap_summary*.csv, attr/<image>.npz (segment map,
annotation-segment flags and the attributions of every model and head). Restarting continues where it stopped.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "swin"))
sys.path.insert(0, str(HERE.parent))
import run_swin as rs  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAPZ = getattr(np, "trapezoid", None) or np.trapz


def load_model(run_dir: Path):
    ck = torch.load(run_dir / "best_model.pth", map_location="cpu", weights_only=False)
    c2i, f2i = dict(ck["coarse2idx"]), dict(ck["fine2idx"])
    m = rs.DualHeadSwin(len(c2i), len(f2i), pretrained=False).to(DEV)
    m.load_state_dict(ck["model_state"])
    m.eval()
    return m, c2i, f2i


def segments_for(img: np.ndarray, ann: np.ndarray, n_seg=50):
    from skimage.segmentation import slic
    import cv2
    H, W = img.shape[:2]
    s = min(1.0, 1024.0 / max(H, W))
    small = cv2.resize(img, (max(1, int(W * s)), max(1, int(H * s))), interpolation=cv2.INTER_AREA) if s < 1 else img
    lab = slic(small, n_segments=n_seg, compactness=10, start_label=0)
    if s < 1:
        lab = cv2.resize(lab.astype(np.int32), (W, H), interpolation=cv2.INTER_NEAREST)
    lab = lab.astype(np.int32)
    is_ann = np.zeros(0, bool)
    if ann is not None and ann.any():
        n, cc = cv2.connectedComponents((ann > 0).astype(np.uint8))
        base = lab.max() + 1
        for k in range(1, n):
            lab[cc == k] = base + k - 1
    # relabel 0..M-1
    uniq, lab = np.unique(lab, return_inverse=True)
    lab = lab.reshape(H, W)
    M = len(uniq)
    area = np.bincount(lab.ravel(), minlength=M) / lab.size
    ann_frac = np.bincount(lab.ravel(), weights=(ann.ravel() > 0).astype(float) if ann is not None else None, minlength=M)
    ann_frac = ann_frac / np.maximum(np.bincount(lab.ravel(), minlength=M), 1)
    return lab, M, area, ann_frac > 0.5


class Explainer:
    def __init__(self, model, img: np.ndarray, lab: np.ndarray, fill: np.ndarray, batch_images=12):
        self.model = model
        H, W = img.shape[:2]
        Hp, Wp = max(H, rs.PATCH_SIZE), max(W, rs.PATCH_SIZE)
        t = torch.zeros(3, Hp, Wp)
        t[:, :H, :W] = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0  # black padding as pad_to_patch
        self.img = t.to(DEV)
        lp = torch.full((Hp, Wp), -1, dtype=torch.long)
        lp[:H, :W] = torch.from_numpy(lab)
        self.lab = lp.to(DEV)
        self.fill = torch.tensor(fill / 255.0, dtype=torch.float32, device=DEV).view(3, 1, 1)
        self.coords = rs.extract_patch_coords(Wp, Hp, rs.PATCH_SIZE, rs.PATCH_STRIDE, 32, shuffle=False)
        self.mean = torch.tensor(rs.MEAN, device=DEV).view(1, 3, 1, 1)
        self.std = torch.tensor(rs.STD, device=DEV).view(1, 3, 1, 1)
        self.batch_images = max(1, int(batch_images * min(1.0, 4e6 / (Hp * Wp))))  # fewer per batch for very large images

    @torch.no_grad()
    def probs(self, Z: np.ndarray):
        """Z: (n, M) 0/1 coalition matrix -> (fine probs (n, K_f), coarse probs (n, K_c)) of the mean patch logits."""
        outs_f, outs_c = [], []
        Zt = torch.from_numpy(Z.astype(np.float32)).to(DEV)
        P = rs.PATCH_SIZE
        for i in range(0, len(Z), self.batch_images):
            zb = Zt[i:i + self.batch_images]
            keep = torch.ones((len(zb),) + tuple(self.lab.shape), device=DEV)
            valid = self.lab >= 0
            keep[:, valid] = zb[:, self.lab[valid]]
            imgs = self.img.unsqueeze(0) * keep.unsqueeze(1) + self.fill.unsqueeze(0) * (1 - keep.unsqueeze(1))
            imgs = torch.where(valid.view(1, 1, *valid.shape), imgs, self.img.unsqueeze(0))  # padding stays black
            patches = torch.stack([imgs[:, :, y:y + P, x:x + P] for x, y in self.coords], 1)  # (b, p, 3, P, P)
            b, p = patches.shape[:2]
            x = (patches.reshape(b * p, 3, P, P) - self.mean) / self.std
            with rs._autocast(DEV):
                cl, fl = self.model(x)
            cl = cl.float().view(b, p, -1).mean(1)
            fl = fl.float().view(b, p, -1).mean(1)
            outs_f.append(F.softmax(fl, 1).cpu().numpy()); outs_c.append(F.softmax(cl, 1).cpu().numpy())
        return np.concatenate(outs_f), np.concatenate(outs_c)


def kernel_shap(fz: np.ndarray, Z: np.ndarray, f_all: float, f_none: float):
    """Weighted least squares with the efficiency constraint; Z excludes the all/none rows."""
    Z = Z.astype(np.float64)  # (uint8 subtraction would wrap around)
    M = Z.shape[1]
    # coalitions were sampled in proportion to the Shapley kernel (sizes by kernel mass, subsets uniform within a
    # size), so every sampled coalition gets the same regression weight
    w = np.ones(len(Z))
    y = fz - f_none
    # eliminate the last variable: phi_M = (f_all - f_none) - sum(phi_1..M-1)
    X = Z[:, :-1] - Z[:, [-1]]
    yy = y - Z[:, -1] * (f_all - f_none)
    WX = X * w[:, None]
    A = X.T @ WX + 1e-6 * np.eye(M - 1)
    phi = np.linalg.solve(A, WX.T @ yy)
    return np.append(phi, (f_all - f_none) - phi.sum())


def sample_coalitions(M, n, rng):
    sizes = np.arange(1, M)
    p = (M - 1) / (sizes * (M - sizes))
    p = p / p.sum()
    Z = np.zeros((n, M), np.uint8)
    for i, k in enumerate(rng.choice(sizes, size=n, p=p)):
        Z[i, rng.choice(M, size=k, replace=False)] = 1
    return Z


def curve(ex: Explainer, order: np.ndarray, M: int, cls: int, head: str, mode: str, steps=10):
    ks = np.unique(np.linspace(0, M, steps + 1).round().astype(int))
    Z = np.ones((len(ks), M), np.uint8) if mode == "deletion" else np.zeros((len(ks), M), np.uint8)
    for r, k in enumerate(ks):
        if mode == "deletion":
            Z[r, order[:k]] = 0
        else:
            Z[r, order[:k]] = 1
    pf, pc = ex.probs(Z)
    v = (pf if head == "fine" else pc)[:, cls]
    x = ks / M
    return float(TRAPZ(v, x)), v.tolist()


def gini(a):
    a = np.sort(np.abs(a))
    if a.sum() == 0:
        return 0.0
    n = len(a)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(a) / (n * a.sum()))


def select_images(split: pd.DataFrame, run_dir: Path, n: int, seed: int) -> pd.DataFrame:
    z = np.load(run_dir / "test_logits.npz", allow_pickle=True)
    labels = list(z["fine_labels"])
    P = z["fine_prob_mean"]
    df = pd.DataFrame({"image_id": z["image_id"], "pred_fine": [labels[i] for i in P.argmax(1)], "conf": P.max(1)})
    df = df.merge(split[["image_id", "fine_label", "coarse_label", "illumination", "meteorite_id"]], on="image_id")
    df["correct"] = df.pred_fine == df.fine_label
    df["conf_bin"] = np.where(df.conf >= df.conf.median(), "high", "low")
    df["stratum"] = df.coarse_label + "|" + df.correct.astype(str) + "|" + df.conf_bin + "|" + df.illumination
    rng = np.random.default_rng(seed)
    pools = {k: list(g.sample(frac=1, random_state=int(rng.integers(1e9))).index) for k, g in df.groupby("stratum")}
    keys = sorted(pools, key=lambda k: rng.random())
    chosen, used_met = [], set()
    while len(chosen) < min(n, len(df)) and any(pools.values()):
        for k in keys:
            while pools[k]:
                i = pools[k].pop()
                if df.loc[i, "meteorite_id"] not in used_met or not any(pools.values()):
                    chosen.append(i); used_met.add(df.loc[i, "meteorite_id"]); break
            if len(chosen) >= n:
                break
    return df.loc[chosen].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-csv", required=True)
    ap.add_argument("--images-dir", required=True, help="original images (segmentation and fill colour)")
    ap.add_argument("--masks-dir", required=True)
    ap.add_argument("--model", action="append", required=True, help="name=RUN_DIR:IMAGES_DIR (images the model sees)")
    ap.add_argument("--select-from", default=None, help="run dir whose test_logits select the images (default: first model)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-images", type=int, default=100)
    ap.add_argument("--n-samples", type=int, default=400)
    ap.add_argument("--n-segments", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    a = ap.parse_args()
    rs.AMP = a.amp
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(a.split_csv, keep_default_na=False, dtype=str)
    models = []
    for spec in a.model:
        name, rest = spec.split("=", 1)
        run, imgs = rest.split(":", 1)
        models.append((name, Path(run), Path(imgs)))
    sel = select_images(split, Path(a.select_from) if a.select_from else models[0][1], a.n_images, a.seed)
    sel.to_csv(out / "selected_images.csv", index=False)
    loaded = {name: load_model(run) for name, run, _ in models}
    rng = np.random.default_rng(a.seed)
    rows = []
    done = set()
    (out / "attr").mkdir(exist_ok=True)
    prev = out / "shap_per_image.csv"
    if prev.exists():  # resume
        old = pd.read_csv(prev)
        rows = old.to_dict("records")
        done = set(zip(old.image_id, old.model))
    t0 = time.time()
    for k, r in sel.iterrows():
        if all((r.image_id, name) in done for name, _, _ in models):
            continue
        store = {}
        orig = np.asarray(Image.open(Path(a.images_dir) / r.image_id).convert("RGB"))
        mpath = Path(a.masks_dir) / (Path(r.image_id).stem + ".png")
        ann = np.asarray(Image.open(mpath).convert("L")) if mpath.exists() else np.zeros(orig.shape[:2], np.uint8)
        if ann.shape != orig.shape[:2]:
            ann = np.zeros(orig.shape[:2], np.uint8)
        lab, M, area, is_ann = segments_for(orig, ann, a.n_segments)
        fill = np.median(orig[ann == 0] if (ann == 0).any() else orig.reshape(-1, 3), axis=0)
        Zr = sample_coalitions(M, a.n_samples, rng)
        for name, run, imgdir in models:
            if (r.image_id, name) in done:
                continue
            model, c2i, f2i = loaded[name]
            i2f = {v: k_ for k_, v in f2i.items()}; i2c = {v: k_ for k_, v in c2i.items()}
            img = np.asarray(Image.open(imgdir / r.image_id).convert("RGB"))
            ex = Explainer(model, img, lab, fill)
            Z = np.vstack([np.ones((1, M), np.uint8), np.zeros((1, M), np.uint8), Zr])
            pf, pc = ex.probs(Z)
            for head, P, i2l, true in (("fine", pf, i2f, r.fine_label), ("coarse", pc, i2c, r.coarse_label)):
                cls = int(P[0].argmax())
                phi = kernel_shap(P[2:, cls], Zr, P[0, cls], P[1, cls])
                pos = np.clip(phi, 0, None)
                ann_share = float(pos[is_ann].sum() / pos.sum()) if pos.sum() > 0 else 0.0
                ann_area = float(area[is_ann].sum())
                order = np.argsort(-phi)
                del_auc, del_curve = curve(ex, order, M, cls, head, "deletion")
                ins_auc, ins_curve = curve(ex, order, M, cls, head, "insertion")
                rnd_del, rnd_ins = [], []
                for _ in range(3):
                    ro = rng.permutation(M)
                    rnd_del.append(curve(ex, ro, M, cls, head, "deletion")[0]); rnd_ins.append(curve(ex, ro, M, cls, head, "insertion")[0])
                top = np.sort(np.abs(phi))[::-1]
                rows.append({"image_id": r.image_id, "model": name, "head": head, "true": true, "pred": i2l[cls],
                             "correct": i2l[cls] == true, "prob": float(P[0, cls]), "illumination": r.illumination,
                             "coarse_label": r.coarse_label, "n_segments": M, "n_annotation_segments": int(is_ann.sum()),
                             "annotation_area_share": ann_area, "annotation_attr_share": ann_share,
                             "annotation_enrichment": ann_share / ann_area if ann_area > 0 else np.nan,
                             "top10pct_abs_share": float(top[:max(1, M // 10)].sum() / max(top.sum(), 1e-12)),
                             "gini_abs": gini(phi), "deletion_auc": del_auc, "insertion_auc": ins_auc,
                             "deletion_auc_random": float(np.mean(rnd_del)), "insertion_auc_random": float(np.mean(rnd_ins)),
                             "efficiency_gap": float(P[0, cls] - P[1, cls] - phi.sum())})
                store[f"{name}|{head}"] = phi.astype(np.float32)
        store["segments"] = lab.astype(np.int16)
        store["is_annotation_segment"] = is_ann
        np.savez_compressed(out / "attr" / (Path(r.image_id).stem + ".npz"), **store)
        pd.DataFrame(rows).to_csv(prev, index=False)
        if k % 5 == 0:
            print(f"explained {k + 1}/{len(sel)} images ({(time.time() - t0) / (k + 1):.1f} s per image)", flush=True)
    D = pd.DataFrame(rows)
    num = ["annotation_area_share", "annotation_attr_share", "annotation_enrichment", "top10pct_abs_share", "gini_abs",
           "deletion_auc", "deletion_auc_random", "insertion_auc", "insertion_auc_random"]
    summ = D.groupby(["model", "head"])[num].mean().reset_index()
    summ["n"] = D.groupby(["model", "head"]).size().values
    summ.to_csv(out / "shap_summary.csv", index=False)
    D.groupby(["model", "head", "correct"])[num].mean().reset_index().to_csv(out / "shap_summary_by_correct.csv", index=False)
    D.groupby(["model", "head", "illumination"])[num].mean().reset_index().to_csv(out / "shap_summary_by_illumination.csv", index=False)
    json.dump({"n_images": len(sel), "n_samples": a.n_samples, "n_segments": a.n_segments, "seed": a.seed,
               "seconds": round(time.time() - t0, 1)}, open(out / "metrics.json", "w"), indent=2)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
