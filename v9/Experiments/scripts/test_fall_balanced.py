#!/usr/bin/env python3
"""Checks of the fall-balanced metrics in Fall_Balanced_Evaluation.py (run: python3 test_fall_balanced.py)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("fb", HERE / "Fall_Balanced_Evaluation.py"); fb = importlib.util.module_from_spec(_s); _s.loader.exec_module(fb)


def point(t):
    labels = sorted(set(t.true)); ix = {f: i for i, f in enumerate(sorted(set(t.fall)))}; A, T, Q = fb.wcounts(t, ix, labels); return fb.scores(A.sum(0), T.sum(0), Q.sum(0)), T


def weighted(t):
    t = t.copy(); t["w"] = 1.0 / t.groupby("fall").fall.transform("size"); return t


# 1. hand-made example: fall F1 has 3 meteorites (2 right), fall F2 has 1 meteorite (wrong) -> A_FB = (2/3 + 0)/2 = 1/3; meteorite-level = 2/4
t = pd.DataFrame({"true": ["a", "a", "b", "b"], "pred": ["a", "a", "a", "a"], "fall": ["F1", "F1", "F1", "F2"], "w": 1.0})
m, _ = point(t); f, T = point(weighted(t))
assert abs(m["accuracy"] - 0.5) < 1e-12 and abs(f["accuracy"] - 1 / 3) < 1e-12, (m, f)
# weighted confusion: class a true weight 2/3, class b true weight 1/3 + 1 -> total = number of falls (2)
assert abs(T.sum() - 2) < 1e-12
# macro-F1 by hand: a: C_aa = 2/3, row 2/3, col 2/3+1/3+1 = 2 -> F1 = 2*(2/3)/(2/3+2) = 0.5; b: C_bb = 0 -> F1 = 0; mean 0.25
assert abs(f["macro_f1"] - 0.25) < 1e-12, f
# precision a = (2/3)/2 = 1/3, b = 0 (never predicted); recall a = 1, b = 0
assert abs(f["macro_precision"] - (1 / 3) / 2) < 1e-12 and abs(f["macro_recall"] - 0.5) < 1e-12, f

# 2. one meteorite per fall: fall-balanced = meteorite level, for random labels
rng = np.random.default_rng(1); n = 300; labs = list("abcdefg")
t = pd.DataFrame({"true": rng.choice(labs, n), "pred": rng.choice(labs + ["zz"], n), "fall": [f"F{i}" for i in range(n)], "w": 1.0})
m, _ = point(t); f, T = point(weighted(t))
assert all(abs(m[k] - f[k]) < 1e-12 for k in m) and abs(T.sum() - n) < 1e-9

# 3. random falls of several meteorites: total weight equals the number of falls, and A_FB equals the mean of per-fall accuracies
fall = rng.integers(0, 80, n); t = pd.DataFrame({"true": rng.choice(labs, n), "pred": rng.choice(labs, n), "fall": [f"F{i}" for i in fall], "w": 1.0}); tw = weighted(t)
f, T = point(tw); assert abs(T.sum() - t.fall.nunique()) < 1e-9
assert abs(f["accuracy"] - (t.true == t.pred).groupby(t.fall).mean().mean()) < 1e-12
print("fall-balanced metric checks: all passed")
