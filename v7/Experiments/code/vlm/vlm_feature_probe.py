#!/usr/bin/env python3
"""Types from the VLM's internal features (vlm_features.py) with two simple classifiers. The VLM itself is not trained.

Rules, fixed on 17 December 2026 before any of these features existed:
  candidates   features: vision and the three decoder layers; classifiers:
                 knn5, knn20  votes of the 5 or 20 most similar training falls (each fall counts once, through its most similar image of a type,
                              weight exp(similarity / 0.05)), so that a fall with many images cannot outvote the others;
                 lin          multinomial logistic regression, L2 penalty 1e-5 to 1e-1 (five values), every training image weighted equally;
                 linbal       the same with types, and falls within a type, weighted equally;
  criterion    macro-F1 for types per meteorite (mean image probability) on the validation falls of the same split, separately for every
               split, because validation falls of one split can be test falls of another; ties: the earlier candidate;
  test         only the chosen candidate is applied to the test falls, once. choice.json is written before the test images are read
               and is never changed. The result is reported whether or not it helps.

    python3 vlm/vlm_feature_probe.py --features RUNS/V_feat_base --splits-dir splits --seeds 0,1,2 --out-dir RUNS/V_feat_base_probe
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402


def macro_f1(y, p):
    return float(np.mean([2 * ((y == c) & (p == c)).sum() / max((y == c).sum() + (p == c).sum(), 1) for c in np.unique(y)]))


def knn(Xtr, ytr, falls, X, K, k, torch, tau=0.05):
    """similarity of every image to every (fall, type) = its most similar image; the k best falls vote"""
    key, uniq = pd.factorize(pd.Series([f"{f}|{t}" for f, t in zip(falls, ytr)])); lab = torch.tensor([int(u.split("|")[1]) for u in uniq], device=X.device)
    S = X @ Xtr.T; G = torch.full((len(X), len(uniq)), -2.0, device=X.device); G.scatter_reduce_(1, torch.tensor(key, device=X.device).expand(len(X), -1), S, "amax")
    v, i = G.topk(min(k, G.shape[1]), dim=1); w = torch.exp((v - v[:, :1]) / tau); P = torch.zeros(len(X), K, device=X.device); P.scatter_add_(1, lab[i], w)
    return (P / P.sum(1, keepdim=True)).cpu().numpy()


def linear(Xtr, ytr, w, X, K, l2, torch):
    torch.manual_seed(0); W = torch.zeros(Xtr.shape[1], K, device=X.device, requires_grad=True); b = torch.zeros(K, device=X.device, requires_grad=True)
    y = torch.tensor(ytr, device=X.device); w = torch.tensor(w / w.sum(), device=X.device, dtype=torch.float32)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=300, history_size=20, line_search_fn="strong_wolfe", tolerance_change=1e-9)

    def step():
        opt.zero_grad(); loss = (w * torch.nn.functional.cross_entropy(Xtr @ W + b, y, reduction="none")).sum() + l2 * (W ** 2).sum(); loss.backward(); return loss
    opt.step(step)
    with torch.no_grad():
        return torch.softmax(X @ W + b, 1).cpu().numpy()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True); ap.add_argument("--splits-dir", required=True); ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"; out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True); seeds = [int(s) for s in a.seeds.split(",")]
    D = [torch.load(f, weights_only=False) for f in sorted(Path(a.features).glob("features_*.pt"))]; ids = [i for d in D for i in d["image_id"]]; pos = {i: k for k, i in enumerate(ids)}
    feats = [q for q in D[0] if q not in ("image_id", "first_token")]; F = {q: torch.cat([d[q] for d in D]).float() for q in feats}
    print(f"{len(ids)} images; features {[(q, F[q].shape[1]) for q in feats]}; splits {seeds}; device {dev}")
    S = {s: pd.read_csv(Path(a.splits_dir) / f"pairing_min50_seed{s}.csv", dtype=str, keep_default_na=False) for s in seeds}; labels = sorted(S[seeds[0]].fine_label.unique()); li = {l: i for i, l in enumerate(labels)}; K = len(labels)
    group = dict(zip(S[seeds[0]].fine_label, S[seeds[0]].coarse_label)); gl = sorted(set(group.values())); G = np.array([gl.index(group[l]) for l in labels])      # broad group = group of the predicted type, as for the free-text VLM
    CL = ["knn5", "knn20"] + [f"{k}|{l}" for k in ("lin", "linbal") for l in ("1e-05", "0.0001", "0.001", "0.01", "0.1")]; cands = [(q, c) for q in feats for c in CL]

    def parts(s, q, part):
        d = S[s][S[s].image_id.isin(pos)]; tr, te = d[d.split == "train"], d[d.split == part]
        A, B = F[q][[pos[i] for i in tr.image_id]], F[q][[pos[i] for i in te.image_id]]; m, sd = A.mean(0), A.std(0).clamp_min(1e-6); A, B = (A - m) / sd, (B - m) / sd
        return tr, te, A.to(dev), B.to(dev)

    def predict(s, q, c, part):
        tr, te, A, B = parts(s, q, part); y = tr.fine_label.map(li).to_numpy()
        if c.startswith("knn"):
            n = torch.nn.functional.normalize; return te, knn(n(A, dim=1), y, tr.group_id.to_numpy(), n(B, dim=1), K, int(c[3:]), torch)
        kind, l2 = c.split("|"); w = np.ones(len(tr))
        if kind == "linbal":
            t = tr.groupby("fine_label").group_id.transform("nunique"); g = tr.groupby(["fine_label", "group_id"]).image_id.transform("size"); w = (1 / (t * g)).to_numpy()
        z = A.shape[1] ** .5; return te, linear(A / z, y, w, B / z, K, float(l2), torch)      # unit-scale inputs

    def scores(te, P):
        g, u = pd.factorize(te.meteorite_id); Q = np.zeros((len(u), K)); np.add.at(Q, g, P); Q /= np.bincount(g)[:, None]; y = te.fine_label.map(li).to_numpy(); ym = np.zeros(len(u), int); ym[g] = y; yc = te.coarse_label.map({c: i for i, c in enumerate(gl)}).to_numpy(); ycm = np.zeros(len(u), int); ycm[g] = yc
        return {"type_f1_meteorite": macro_f1(ym, Q.argmax(1)), "type_accuracy_meteorite": float((Q.argmax(1) == ym).mean()), "type_accuracy_image": float((P.argmax(1) == y).mean()), "type_f1_image": macro_f1(y, P.argmax(1)),
                "group_accuracy_meteorite": float((G[Q.argmax(1)] == ycm).mean()), "group_accuracy_image": float((G[P.argmax(1)] == yc).mean())}

    cf = out / "choice.json"
    if not cf.exists():
        rows = []
        for q, c in cands:
            for s in seeds:
                te, P = predict(s, q, c, "val"); rows.append({"feature": q, "classifier": c, "split": s, **scores(te, P)})
            print(f"  {q:7s} {c:14s} validation type macro-F1 per meteorite {np.mean([r['type_f1_meteorite'] for r in rows[-len(seeds):]]):.3f}")
        V = pd.DataFrame(rows); V.round(5).to_csv(out / "validation_scores.csv", index=False); pick = {}
        for s in seeds:
            b = V[V.split == s].type_f1_meteorite.round(10); b = V.loc[b.idxmax()]; pick[str(s)] = {"feature": b.feature, "classifier": b.classifier, "validation_macro_f1": float(b.type_f1_meteorite)}
        cf.write_text(json.dumps({"chosen_per_split": pick, "candidates": len(cands)}, indent=2))
    ch = json.loads(cf.read_text()); print("chosen on validation:", {s: (v["feature"], v["classifier"]) for s, v in ch["chosen_per_split"].items()}); rows = []
    for s in seeds:
        q, c = ch["chosen_per_split"][str(s)]["feature"], ch["chosen_per_split"][str(s)]["classifier"]
        for part in ("val", "test"):
            te, P = predict(s, q, c, part); np.savez_compressed(out / f"{part}_probs_split{s}.npz", image_id=te.image_id.to_numpy(str), prob=P, labels=np.array(labels), true=te.fine_label.map(li).to_numpy())
            if part == "test":
                rows.append({"split": s, "images": len(te), **scores(te, P)})
    R = pd.DataFrame(rows); R.round(5).to_csv(out / "test_scores.csv", index=False); print(R.round(3).to_string(index=False))
    common.write_json({"choice": ch, "test_mean": {k: round(float(R[k].mean()), 5) for k in R.columns[2:]}, "environment": common.environment_info()}, out / "metrics.json")


if __name__ == "__main__":
    main()
