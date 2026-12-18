"""Evaluation library for the v7 revision (brief section 4).

All confidence intervals resample whole clusters (the fall/pairing group of the split, or the meteorite), never
single images, because images of one meteorite are not independent. Bootstrap: 10,000 resamples, seed 0,
percentile intervals. Paired comparisons resample the same clusters for both models.

Functions take a 'pred' DataFrame with at least:
    image_id, cluster, meteorite_id, true_fine, pred_fine, true_coarse, pred_coarse
and optionally a probability matrix P (n x K, rows aligned with pred) over the label list 'labels'.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

B_DEFAULT = 10_000


# ------------------------------------------------------------------ cluster bootstrap machinery
def cluster_weights(clusters: np.ndarray, B: int = B_DEFAULT, seed: int = 0):
    """Return (codes, W): W[b, k] = how often cluster k is drawn in resample b (multinomial with equal probs)."""
    codes, uniq = pd.factorize(pd.Series(clusters))
    k = len(uniq)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(k, np.full(k, 1.0 / k), size=B).astype(np.float32)
    return codes, W


def per_cluster_sum(codes: np.ndarray, values: np.ndarray, k: int) -> np.ndarray:
    """values: (n,) or (n, m) -> (k,) or (k, m) sums per cluster."""
    if values.ndim == 1:
        return np.bincount(codes, weights=values, minlength=k)
    out = np.zeros((k, values.shape[1]))
    np.add.at(out, codes, values)
    return out


def _f1_from_counts(tp, fp, fn, mask=None):
    """Macro-F1 over classes (last axis); classes with tp+fp+fn == 0 are left out (sklearn zero_division
    behaviour for labels that are absent from both truth and prediction)."""
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), np.nan)
    if mask is not None:
        f1 = np.where(mask, f1, np.nan)
    return np.nanmean(f1, axis=-1)


def confusion_parts(y_true, y_pred, labels):
    """One-hot TP/FP/FN indicator matrices (n x K) and the support of each class."""
    idx = {l: i for i, l in enumerate(labels)}
    n, K = len(y_true), len(labels)
    t = np.array([idx.get(v, -1) for v in y_true])
    p = np.array([idx.get(v, -1) for v in y_pred])
    TP = np.zeros((n, K)); FP = np.zeros((n, K)); FN = np.zeros((n, K))
    ok = t == p
    rows = np.arange(n)
    TP[rows[ok & (t >= 0)], t[ok & (t >= 0)]] = 1
    FN[rows[~ok & (t >= 0)], t[~ok & (t >= 0)]] = 1
    FP[rows[~ok & (p >= 0)], p[~ok & (p >= 0)]] = 1
    return TP, FP, FN


def metric_point(y_true, y_pred, labels_eval):
    """Point estimates: accuracy, balanced accuracy (= macro recall over true classes), macro P/R/F1, weighted F1.
    labels_eval: classes over which macro scores are averaged (the true classes of the evaluation set, plus
    predicted classes if 'union' is wanted by the caller)."""
    from sklearn.metrics import f1_score, precision_score, recall_score, balanced_accuracy_score
    y_true, y_pred = list(y_true), list(y_pred)
    return {
        "accuracy": float(np.mean([a == b for a, b in zip(y_true, y_pred)])),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=labels_eval, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=labels_eval, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels_eval, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels_eval, average="weighted", zero_division=0)),
    }


def bootstrap_acc_f1(y_true, y_pred, clusters, labels_eval, B=B_DEFAULT, seed=0, W=None, codes=None):
    """Cluster-bootstrap distributions of accuracy and macro-F1 (vectorised). Returns dict of arrays (B,)."""
    if W is None:
        codes, W = cluster_weights(clusters, B, seed)
    k = W.shape[1]
    corr = np.array([a == b for a, b in zip(y_true, y_pred)], dtype=float)
    cs = per_cluster_sum(codes, corr, k)
    cn = per_cluster_sum(codes, np.ones(len(corr)), k)
    acc = (W @ cs) / np.maximum(W @ cn, 1e-12)
    TP, FP, FN = confusion_parts(y_true, y_pred, labels_eval)
    tp, fp, fn = (W @ per_cluster_sum(codes, M, k) for M in (TP, FP, FN))
    # restrict macro-F1 to classes present in the resampled truth (as sklearn would with labels = true classes)
    sup = W @ per_cluster_sum(codes, TP + FN, k)
    f1 = _f1_from_counts(tp, fp, fn, mask=sup > 0)
    return {"accuracy": acc, "macro_f1": f1}


def ci(a, level=0.95):
    a = np.asarray(a, float)
    a = a[~np.isnan(a)]
    lo, hi = np.percentile(a, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


# ------------------------------------------------------------------ probabilities
def topk_accuracy(P, true_idx, k):
    if P is None:
        return np.nan
    top = np.argsort(-P, axis=1)[:, :k]
    return float(np.mean([t in row for t, row in zip(true_idx, top)]))


def calibration(P, true_idx, n_bins=15):
    """ECE (equal-width confidence bins), Brier score (multi-class, sum over classes), NLL."""
    P = np.clip(np.asarray(P, float), 1e-12, 1.0)
    conf = P.max(1)
    pred = P.argmax(1)
    correct = (pred == true_idx).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    onehot = np.zeros_like(P)
    onehot[np.arange(len(P)), true_idx] = 1
    brier = float(((P - onehot) ** 2).sum(1).mean())
    nll = float(-np.log(P[np.arange(len(P)), true_idx]).mean())
    return {"ece": float(ece), "brier": brier, "nll": nll, "mean_confidence": float(conf.mean())}


def fit_temperature(logits, true_idx):
    """Temperature scaling on validation logits (minimise NLL over T in [0.05, 20], log-spaced grid + refinement)."""
    logits = np.asarray(logits, float)

    def nll(T):
        z = logits / T
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -lp[np.arange(len(z)), true_idx].mean()

    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 200))
    best = grid[np.argmin([nll(t) for t in grid])]
    fine = np.linspace(best * 0.9, best * 1.1, 101)
    return float(fine[np.argmin([nll(t) for t in fine])])


def softmax(z):
    z = np.asarray(z, float)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def risk_coverage(score, correct):
    """Selective classification: sort by confidence score (high first). Returns coverage, risk, accuracy arrays
    and AURC (area under the risk-coverage curve)."""
    order = np.argsort(-np.asarray(score, float), kind="stable")
    c = np.asarray(correct, float)[order]
    n = len(c)
    cov = np.arange(1, n + 1) / n
    acc = np.cumsum(c) / np.arange(1, n + 1)
    risk = 1 - acc
    return cov, risk, acc, float(np.trapezoid(risk, cov))


# ------------------------------------------------------------------ meteorite-level aggregation
def aggregate_meteorite(df, P=None, logits=None, labels=None, method="mean_prob"):
    """One prediction per meteorite. df rows align with P/logits. Returns DataFrame meteorite_id, true, pred, conf.
    methods: mean_prob, mean_logit, majority (ties -> higher mean probability, else first label), conf_weighted."""
    rows = []
    for m, g in df.groupby("meteorite_id", sort=False):
        idx = g.index.to_numpy()
        true = g["true_fine"].iloc[0]
        if method == "mean_prob" and P is not None:
            v = P[idx].mean(0); pred, conf = labels[int(v.argmax())], float(v.max())
        elif method == "mean_logit" and logits is not None:
            v = softmax(logits[idx].mean(0, keepdims=True))[0]; pred, conf = labels[int(v.argmax())], float(v.max())
        elif method == "conf_weighted" and P is not None:
            w = P[idx].max(1, keepdims=True)
            v = (P[idx] * w).sum(0) / w.sum(); pred, conf = labels[int(v.argmax())], float(v.max())
        else:  # majority vote over image predictions
            vc = g["pred_fine"].value_counts()
            top = vc[vc == vc.max()].index.tolist()
            if len(top) > 1 and P is not None:
                mp = P[idx].mean(0)
                top.sort(key=lambda l: -mp[labels.index(l)] if l in labels else 0)
            pred, conf = top[0], float(vc.max() / len(g))
        rows.append({"meteorite_id": m, "cluster": g["cluster"].iloc[0], "true_fine": true, "pred_fine": pred,
                     "true_coarse": g["true_coarse"].iloc[0], "conf": conf, "n_images": len(g)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ paired comparisons
def mcnemar_exact(correct_a, correct_b):
    a = np.asarray(correct_a, bool); b = np.asarray(correct_b, bool)
    n01 = int((a & ~b).sum()); n10 = int((~a & b).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else float(min(1.0, 2 * binomtest(min(n01, n10), n, 0.5, alternative="less").pvalue))
    return {"a_only_correct": n01, "b_only_correct": n10, "p_mcnemar_exact": p}


def paired_bootstrap(y_true, pred_a, pred_b, clusters, labels_eval, B=B_DEFAULT, seed=0):
    """Cluster bootstrap of differences (a - b) in accuracy and macro-F1 with one set of resamples."""
    codes, W = cluster_weights(clusters, B, seed)
    da = bootstrap_acc_f1(y_true, pred_a, clusters, labels_eval, W=W, codes=codes)
    db = bootstrap_acc_f1(y_true, pred_b, clusters, labels_eval, W=W, codes=codes)
    out = {}
    pa = metric_point(y_true, pred_a, labels_eval); pb = metric_point(y_true, pred_b, labels_eval)
    for m in ("accuracy", "macro_f1"):
        d = da[m] - db[m]
        d = d[~np.isnan(d)]
        lo, hi = ci(d)
        p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        out[m] = {"diff": pa[m] - pb[m], "ci_low": lo, "ci_high": hi, "p_bootstrap": p}
    return out


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def cohens_h(p1, p2):
    """Effect size for two proportions."""
    return float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2)))
