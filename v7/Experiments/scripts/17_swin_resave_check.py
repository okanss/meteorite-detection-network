#!/usr/bin/env python3
"""Missing control of 13_statistics.py, family D: the December Swin models (9 and 30 epochs) on the image-level (v6) test images,
original, re-saved only, labels hidden, random areas hidden. Runs on an Apple GPU or CPU in float32, with the functions of
code/swin/run_swin.py (same patches, same mean of patch logits). Fixed before any result was seen:
  main test     labels hidden - re-saved only          main control  random areas hidden - re-saved only
  cause check   re-saved with full colour resolution (JPEG 4:4:4) - original, against re-saved only (4:2:0) - original
    python3 17_swin_resave_check.py score   --work DIR --ckpts DIR --split swin_min50.csv --out OUT
    python3 17_swin_resave_check.py compare --runs RUNS --root .. --v2 FILE --out OUT
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
VAR = ["orig", "q95", "q95_444", "mask_all", "random_mask"]
MODELS = {"e30": "C_swin_e30", "e09": "C_swin_e09"}


def score(a):
    import cv2
    import torch
    from PIL import Image
    sys.path[:0] = [str(H.parent / "code" / "swin"), str(H.parent / "code")]
    import run_swin as rs
    W, out = Path(a.work), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(a.split, dtype=str, keep_default_na=False); t = s[s.split == "test"].reset_index(drop=True)
    dirs = {v: (W / "orig" if v == "orig" else W / "var" / v) for v in VAR}; dirs["q95_444"].mkdir(parents=True, exist_ok=True)
    for i in t.image_file:
        if not (dirs["q95_444"] / i).exists():
            cv2.imwrite(str(dirs["q95_444"] / i), cv2.imread(str(W / "orig" / i), cv2.IMREAD_COLOR), [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu"); tf = rs.T.Compose([rs.T.ToTensor(), rs.T.Normalize(rs.MEAN, rs.STD)])
    for m, folder in MODELS.items():
        ck = torch.load(Path(a.ckpts) / folder / "best_model.pth", map_location="cpu", weights_only=False); c2i, f2i = dict(ck["coarse2idx"]), dict(ck["fine2idx"])
        f2c = {f2i[f]: c2i[c] for f, c in s[["fine_label", "coarse_label"]].drop_duplicates().itertuples(index=False)}
        net = rs.DualHeadSwin(len(c2i), len(f2i), pretrained=False, alpha=.3, consistency=0.0, fine_to_coarse=f2c); net.load_state_dict(ck["model_state"]); net.eval().to(dev)
        i2f, i2c = {i: l for l, i in f2i.items()}, {i: l for l, i in c2i.items()}
        for v in VAR:
            dst = out / f"{m}_{v}.csv"
            if dst.exists():
                continue
            t0, rows = time.time(), []
            for n, r in enumerate(t.itertuples(), 1):
                P = torch.stack([tf(p) for p in rs.extract_patches_from_image(Image.open(dirs[v] / r.image_file).convert("RGB"), max_patches=32)]).to(dev)
                with torch.no_grad():
                    c, f = net(P)[:2]
                c, f = c.float().mean(0).cpu().numpy(), f.float().mean(0).cpu().numpy()
                rows.append({"image_id": r.image_id, "true_fine": r.fine_label, "true_coarse": r.coarse_label, "pred_fine": i2f[int(f.argmax())], "pred_coarse": i2c[int(c.argmax())], "n_patches": len(P), **{f"f{k}": x for k, x in enumerate(f)}})
                if n in (50, 400):
                    print(f"  {m} {v}: {n}/{len(t)}, {(time.time() - t0) / n:.2f} s per image", flush=True)
            d = pd.DataFrame(rows); d.to_csv(dst, index=False)
            print(f"{m} {v}: group {(d.pred_coarse == d.true_coarse).mean():.4f}, type {(d.pred_fine == d.true_fine).mean():.4f}, {time.time() - t0:.0f} s", flush=True)


def compare(a):
    sys.path.insert(0, str(H)); import v7eval as ev
    spec = importlib.util.spec_from_file_location("st", H / "13_statistics.py"); st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
    D = st.Data(Path(a.runs), Path(a.root), Path(a.v2)); out = Path(a.out); rows, sc = [], []
    for m, folder in MODELS.items():
        for v in VAR:
            p = pd.read_csv(out / f"{m}_{v}.csv", dtype={"image_id": str}); P = p[[c for c in p if c[0] == "f" and c[1:].isdigit()]].values
            for k, c in (("meteorite_id", "meteorite_id"), ("cluster", "fall_group_id"), ("illumination", "illumination"), ("subset", "subset")):
                p[k] = p.image_id.map(D.M[c])
            D.cache[f"{m}_{v}"] = (p, {})
            for lev in ("fine", "coarse"):
                d = st.dist(D, [f"{m}_{v}"], lev); r = {"model": m, "images": v, "level": lev}
                for k in d:
                    r[k] = d[k][0]; r[f"{k}_low"], r[f"{k}_high"] = ev.ci(d[k][1])
                sc.append(r)
            D.cache[f"{m}_{v}_logits"] = P
        a100 = D.pred(f"A_{folder}_test")[0].set_index("image_id").reindex(D.cache[f"{m}_orig"][0].image_id)
        o = D.cache[f"{m}_orig"][0]; print(f"{m}: same type answer as on the A100: {(a100.pred_fine.values == o.pred_fine.values).mean():.4f}, same group: {(a100.pred_coarse.values == o.pred_coarse.values).mean():.4f}")
        for x, y in (("q95", "orig"), ("q95_444", "orig"), ("mask_all", "q95"), ("random_mask", "q95"), ("mask_all", "random_mask")):
            X, Y = D.cache[f"{m}_{x}"][0], D.cache[f"{m}_{y}"][0]
            print(f"   {x} vs {y}: type answers changed {(X.pred_fine != Y.pred_fine).mean():.3f}, mean |logit change| {np.abs(D.cache[f'{m}_{x}_logits'] - D.cache[f'{m}_{y}_logits']).mean():.3f}")
        for txt, x, y in (("labels hidden - re-saved only", "mask_all", "q95"), ("random areas hidden - re-saved only", "random_mask", "q95"), ("labels hidden - random areas hidden", "mask_all", "random_mask"), ("re-saved only - original", "q95", "orig"),
                          ("re-saved with full colour - original", "q95_444", "orig"), ("labels hidden - original", "mask_all", "orig")):
            for lev in ("fine", "coarse"):
                dx, dy = st.dist(D, [f"{m}_{x}"], lev), st.dist(D, [f"{m}_{y}"], lev)
                for k in dx:
                    d = dx[k][1] - dy[k][1]; lo, hi = ev.ci(d); rows.append({"model": m, "comparison": txt, "level": lev, "metric": k, "first": dx[k][0], "second": dy[k][0], "difference": dx[k][0] - dy[k][0], "low": lo, "high": hi, "p_bootstrap": float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 2 / len(d)))})
    C = pd.DataFrame(rows)
    for _, i in C.groupby(["model", "metric"]).groups.items():
        C.loc[i, "p_holm"] = ev.holm(C.loc[i, "p_bootstrap"])
    S = pd.DataFrame(sc); S.round(7).to_csv(out / "scores.csv", index=False); C.round(7).to_csv(out / "comparisons.csv", index=False)
    print(S.round(3).to_string(index=False)); print(C.round(7).to_string(index=False))


ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["score", "compare"])
for x in ("--work", "--ckpts", "--split", "--out", "--runs", "--root", "--v2"):
    ap.add_argument(x)
a = ap.parse_args(); {"score": score, "compare": compare}[a.what](a)
