"""Shared by all v8 techniques (V8_Protocol.md): the split, temperatures, one answer per meteorite and the criterion.

One answer per meteorite: the type with the highest mean probability over its images; the broad group is the group of that type.
Criterion for every choice: macro-averaged F1 for types per meteorite, averaged over the true types of the evaluated set.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

CRITERION = "type_f1_meteorite"


def load_split(splits_dir, seed=0, subset="min50"):
    """image_id -> fine_label, coarse_label, meteorite_id, group_id (fall), split"""
    d = pd.read_csv(Path(splits_dir) / f"pairing_{subset}_seed{seed}.csv", dtype=str, keep_default_na=False)
    return d.set_index("image_id")


def group_map(splits_dir, seed=0):
    d = pd.read_csv(Path(splits_dir) / f"pairing_all_seed{seed}.csv", dtype=str, keep_default_na=False)
    return dict(zip(d.fine_label, d.coarse_label))


def softmax(z):
    z = np.asarray(z, float); z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(scores, true_idx):
    """minimise the validation NLL over T in [0.05, 20] (log grid, then refinement); as v7eval.fit_temperature"""
    s = np.asarray(scores, float); true_idx = np.asarray(true_idx)

    def nll(t):
        z = s / t; z = z - z.max(1, keepdims=True); lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -lp[np.arange(len(z)), true_idx].mean()
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 200)); best = grid[np.argmin([nll(t) for t in grid])]
    fine = np.linspace(best * 0.9, best * 1.1, 101)
    return float(fine[np.argmin([nll(t) for t in fine])])


def align(ids, P, labels, order_ids, order_labels):
    """rows in order_ids, columns in order_labels"""
    pos = {i: n for n, i in enumerate(ids)}; lp = {l: n for n, l in enumerate(labels)}
    assert set(order_ids) <= set(pos), "missing images"; assert set(order_labels) == set(lp), "different types"
    return np.asarray(P)[[pos[i] for i in order_ids]][:, [lp[l] for l in order_labels]]


def scores(P, labels, d, groups):
    """P: probabilities (rows = d.index). Returns the criterion and the other v7 measures."""
    from sklearn.metrics import f1_score
    labels = np.asarray(labels); P = np.asarray(P, float); assert P.shape == (len(d), len(labels))
    pi = labels[P.argmax(1)]; t = d.fine_label.to_numpy()
    Q = pd.DataFrame(P, index=d.index).groupby(d.meteorite_id.values).mean(); m = d.groupby("meteorite_id").fine_label.first().reindex(Q.index)
    pm = labels[Q.to_numpy().argmax(1)]; lev_i, lev_m = sorted(set(t)), sorted(set(m))
    g = lambda a: np.array([groups[x] for x in a])
    return {"images": len(d), "meteorites": len(m),
            "type_f1_meteorite": float(f1_score(m, pm, labels=lev_m, average="macro", zero_division=0)),
            "type_accuracy_meteorite": float((pm == m.to_numpy()).mean()),
            "type_accuracy_image": float((pi == t).mean()),
            "type_f1_image": float(f1_score(t, pi, labels=lev_i, average="macro", zero_division=0)),
            "group_accuracy_meteorite": float((g(pm) == g(m.to_numpy())).mean()),
            "group_accuracy_image": float((g(pi) == g(t)).mean())}


def save_probs(path, ids, P, labels, true_labels):
    labels = list(labels); li = {l: i for i, l in enumerate(labels)}
    np.savez_compressed(path, image_id=np.asarray(ids, dtype=str), prob=np.asarray(P, float), labels=np.asarray(labels),
                        true=np.array([li[x] for x in true_labels]))


def choose(rows, key=CRITERION):
    """the candidate with the highest criterion; ties: the one listed first"""
    best = max(range(len(rows)), key=lambda i: (round(rows[i][key], 10), -i))
    return rows[best]


def write_choice(path, chosen, rule, n):
    p = Path(path)
    if p.exists():
        raise SystemExit(f"{p} exists: the choice is final")
    p.write_text(json.dumps({"rule": rule, "candidates": n, "chosen": chosen}, indent=1, default=str))
