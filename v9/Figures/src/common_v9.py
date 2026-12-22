"""Shared style and data access for the v9 figures (style of v7/Figures/src/common_fig.py). Every number comes from a result file."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent; FIG = SRC.parent; V9 = FIG.parent; PROJ = V9.parent; V7 = PROJ / "v7"; V8 = PROJ / "v8"
SA, LC, SP9 = V9 / "Statistical_Analysis", V9 / "Learning_Curves", V9 / "Experiments/splits_v9"; RUNS = V9 / "Experiments/results_20261221_1949/runs"
BLUE, ORANGE, AQUA, GRAY, LIGHT, INK, INK2 = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#d9d9d9", "#191919", "#555555"
MM = 1 / 25.4; COL = {"group": BLUE, "type": ORANGE}; UNITS = ["image", "meteorite", "fall-balanced meteorite"]; UL = {"image": "Image", "meteorite": "Meteorite", "fall-balanced meteorite": "Fall-balanced"}
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"], "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.2, "ytick.major.size": 2.2, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.axisbelow": True, "figure.dpi": 150})
E = dict(fmt="none", ecolor=INK, elinewidth=.7, capsize=1.8, capthick=.7)
GROUPS = ["Carbonaceous Chondrites", "Achondrites", "Ordinary Chondrites", "Enstatite Chondrites", "Stony Irons"]
SHORT = {"Carbonaceous Chondrites": "Carbonaceous", "Achondrites": "Achondrites", "Ordinary Chondrites": "Ordinary", "Enstatite Chondrites": "Enstatite", "Stony Irons": "Stony irons"}


def short(t):
    return (t.replace(" Chondrite", "").replace("CV 3.", "CV3.").replace(" Oxidized A", " ox.").replace(" Reduced", " red.").replace("Unbrecciated", "unbrecc.").replace("Brecciated", "brecc.").replace("Polymict", "polymict")
            .replace("Achon. Ungrouped", "Achondrite ungr.").replace("(Impact Melt)", "impact melt"))


class Fig:
    """figure in millimetres; ax(x, y, w, h) with y from the top; letter(x, y, 'a', title)"""
    def __init__(s, w, h): s.w, s.h, s.f = w, h, plt.figure(figsize=(w * MM, h * MM))
    def ax(s, x, y, w, h): return s.f.add_axes([x / s.w, 1 - (y + h) / s.h, w / s.w, h / s.h])
    def text(s, x, y, t, **k): return s.f.text(x / s.w, 1 - y / s.h, t, **{"fontsize": 6.5, "va": "baseline", **k})
    def letter(s, x, y, l, title=None, dx=4.5):
        s.text(x, y, l, fontsize=9, fontweight="bold")
        if title: s.text(x + dx, y, title, fontsize=7.5)
    def save(s, name): s.f.savefig(FIG / f"{name}.pdf"); s.f.savefig(FIG / f"{name}.png", dpi=400); plt.close(s.f); print("saved", FIG / f"{name}.png")


def grid(ax, axis="y"): ax.grid(axis=axis, color="#e6e6e6", lw=.5)


def dot(ax, v, y, c, fill=True, lw=1.4, ms=5, text=None, dy=.2, fs=6.3):
    """point with interval; v = (value, low, high) in axis units"""
    ax.plot(v[1:], [y, y], color=c, lw=lw, solid_capstyle="round", zorder=2); ax.plot(v[0], y, "o", color=c if fill else "white", ms=ms, mec="white" if fill else c, mew=.6 if fill else 1.1, zorder=3)
    if text: ax.text(v[0], y + dy, text, ha="center", va="bottom", fontsize=fs)


def tri(r, m="accuracy", k=100): return [r[m] * k, r[f"{m}_low"] * k, r[f"{m}_high"] * k]
