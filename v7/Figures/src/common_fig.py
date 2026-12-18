"""Shared style and data access for the v7 figures. Every number comes from the result files."""
import importlib.util
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent; FIG = SRC.parent; ROOT = FIG.parent; EXP = ROOT / "Experiments"; RUNS = EXP / "results_20261218/runs"; AN = EXP / "analysis"
sys.path.insert(0, str(EXP / "scripts"))
import v7eval as ev  # noqa: E402,F401
_s = importlib.util.spec_from_file_location("st", EXP / "scripts/13_statistics.py"); st = importlib.util.module_from_spec(_s); _s.loader.exec_module(st)
D = st.Data(RUNS, ROOT, ROOT.parent / "runpod_results/E1_vlm_fine/answers_scored.csv")

BLUE, ORANGE, AQUA, GRAY, LIGHT, INK, INK2 = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#d9d9d9", "#191919", "#555555"   # first three slots validated for all pairs
MM = 1 / 25.4
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"], "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.2, "ytick.major.size": 2.2, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.axisbelow": True, "figure.dpi": 150})
GROUPS = ["Carbonaceous Chondrites", "Achondrites", "Ordinary Chondrites", "Enstatite Chondrites", "Stony Irons"]
SHORT = {"Carbonaceous Chondrites": "Carbonaceous", "Achondrites": "Achondrites", "Ordinary Chondrites": "Ordinary", "Enstatite Chondrites": "Enstatite", "Stony Irons": "Stony irons"}


def short(t):
    return (t.replace(" Chondrite", "").replace("CV 3.", "CV3.").replace(" Oxidized A", " ox.").replace(" Reduced", " red.").replace("Unbrecciated", "unbrecc.").replace("Brecciated", "brecc.").replace("Polymict", "polymict")
            .replace("Achon. Ungrouped", "Achondrite ungr.").replace("(Impact Melt)", "impact melt"))


def panel(ax, letter, dx=-.02, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom", color=INK)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color="#e6e6e6", lw=.5)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png", dpi=400); plt.close(fig); print("saved", name)


def results():
    return pd.read_csv(ROOT / "Experiment_Results.csv")


def averages():
    return pd.read_csv(AN / "stats/Three_Split_Averages.csv")
