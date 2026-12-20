"""Fig. 3 of manuscript v8: the v7 figure plus the v8 combination (VLM features of the VLM fine-tuned on each split + whole-image Swin) in panels b and c.
Copy of Revision_v7/Figures/src/fig3.py; the v8 row reads Revision_v8/Experiments/analysis_v8/v8_Confirmation_Results.csv. Output: Revision_v8/Figures."""
import sys
from pathlib import Path
V8 = Path(__file__).resolve().parents[2]; V7 = V8.parent / ("Revision_v7" if (V8.parent / "Revision_v7").exists() else "v7")   # local folder, or v7/ in the GitHub repository
sys.path.insert(0, str(V7 / "Figures/src"))
from common_fig import *  # noqa: E402
CR = pd.read_csv(V8 / "Experiments/analysis_v8/v8_Confirmation_Results.csv"); CR = CR[CR.system == "chosen"]; OUT8 = V8 / "Figures"
for _l in ("type", "group"):   # the Swin means of v8 and v7 come from the same code
    for _u in ("image", "meteorite"):
        _x = pd.read_csv(V8 / "Experiments/analysis_v8/v8_Confirmation_Results.csv").query("system == 'swin' and split == 'three-split average' and level == @_l and unit == @_u").iloc[0]; _y = averages().query("model == 'Swin, whole image' and level == @_l and unit == @_u").iloc[0]
        assert abs(_x.accuracy - _y.accuracy) < 2e-6 and abs(_x.macro_f1 - _y.macro_f1) < 2e-6
R = results(); A = averages(); m = R[R.unit == "meteorite"].set_index(["run", "level"]); a = A[A.unit == "meteorite"].set_index(["model", "level"]); ai = A[A.unit == "image"].set_index(["model", "level"])
fig = plt.figure(figsize=(180 * MM, 118 * MM)); e = dict(fmt="none", ecolor=INK, elinewidth=.7, capsize=1.8, capthick=.7)
ax = fig.add_axes([.065, .60, .37, .33]); panel(ax, "a", -.10)
L = [("Image-level\nsplit", m.loc["S_E1_orig_A"]), ("Meteorite-\ndisjoint", m.loc["S_metdisj_masked"]), ("Fall-disjoint\n(three splits)", a.loc["Swin, patches"])]
for j, (lev, c, lab) in enumerate((("group", BLUE, "Group (5 classes)"), ("type", ORANGE, "Type (32 classes)"))):
    v = np.array([x[1].loc[lev, ["accuracy", "accuracy_low", "accuracy_high"]].astype(float).values for x in L]) * 100; x = np.arange(3) + (j - .5) * .36
    ax.bar(x, v[:, 0], .33, color=c, label=lab); ax.errorbar(x, v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], **e)
    for p, q in zip(x, v): ax.text(p, q[2] + 2, f"{q[0]:.0f}", ha="center", fontsize=6.5)
ax.set_xticks(range(3), [x[0] for x in L]); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("Accuracy per meteorite (%)"); grid(ax); ax.tick_params(axis="x", length=0); ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.17), columnspacing=1.2, handlelength=1.2)
MODELS = ["DenseNet121, fine", "Swin, patches", "Swin, whole image", "Swin, whole image, balanced"]; N = {"DenseNet121, fine": "DenseNet121", "Swin, patches": "Swin, patches", "Swin, whole image": "Swin, whole image", "Swin, whole image, balanced": "Swin, balanced"}
per = {"DenseNet121, fine": st.DENSE, "Swin, patches": st.PATCH, "Swin, whole image": st.WHOLE, "Swin, whole image, balanced": st.FINAL}


def forest(ax, metric, lev, tab, unit, title, xl):
    rr = R[R.unit == unit].set_index(["run", "level"]); ys = np.arange(len(MODELS) + 2)[::-1]
    for y, n in zip(ys, MODELS):
        r = tab.loc[(n, lev)]; v = [r[metric], r[f"{metric}_low"], r[f"{metric}_high"]]; k = 100 if metric == "accuracy" else 1; c = BLUE if lev == "group" else ORANGE
        ax.plot([v[1] * k, v[2] * k], [y, y], color=c, lw=1.4, solid_capstyle="round"); ax.plot([rr.loc[(q, lev), metric] * k for q in per[n]], [y - .24] * 3, "|", color=GRAY, ms=4, mew=.8); ax.plot(v[0] * k, y, "o", color=c, ms=5, mec="white", mew=.6); ax.text(v[0] * k, y + .2, f"{v[0]*k:.0f}" if k == 100 else f"{v[0]:.2f}", ha="center", va="bottom", fontsize=6.3)
    q8 = CR[(CR.level == lev) & (CR.unit == unit)].set_index("split"); r = q8.loc["three-split average"]; k = 100 if metric == "accuracy" else 1; c = BLUE if lev == "group" else ORANGE; y = ys[-2]     # v8 combination, mean of three splits
    ax.plot([r[f"{metric}_low"] * k, r[f"{metric}_high"] * k], [y, y], color=c, lw=1.4, solid_capstyle="round"); ax.plot([q8.loc[f"split {s}", metric] * k for s in (1, 2, 3)], [y - .24] * 3, "|", color=GRAY, ms=4, mew=.8)
    ax.plot(r[metric] * k, y, "o", color=c, ms=5, mec="white", mew=.6); ax.text(r[metric] * k, y + .2, f"{r[metric]*k:.0f}" if k == 100 else f"{r[metric]:.2f}", ha="center", va="bottom", fontsize=6.3)
    r = rr.loc[("V_masked_B0_test", lev)]; y = ys[-1]
    ax.plot([r[f"{metric}_low"] * k, r[f"{metric}_high"] * k], [y, y], color=c, lw=1.4, solid_capstyle="round"); ax.plot(r[metric] * k, y, "o", color="white", ms=5, mec=c, mew=1.1); ax.text(r[metric] * k, y + .2, f"{r[metric]*k:.0f}" if k == 100 else f"{r[metric]:.2f}", ha="center", va="bottom", fontsize=6.3)
    ax.set_yticks(ys, [N[n] for n in MODELS] + ["VLM features + Swin", "VLM (split 1 only)"]); ax.set_ylim(-.5, len(MODELS) + 1.6); ax.set_xlabel(title); ax.set_xlim(*xl); grid(ax, "x"); ax.tick_params(axis="y", length=0)


b = fig.add_axes([.60, .60, .165, .33]); panel(b, "b", -.62); forest(b, "accuracy", "group", a, "meteorite", "Group accuracy (%)", (70, 100)); b.set_title("Per meteorite, unseen falls", loc="left")
c_ = fig.add_axes([.815, .60, .165, .33]); forest(c_, "accuracy", "type", a, "meteorite", "Type accuracy (%)", (35, 65)); c_.set_yticklabels([])
d = fig.add_axes([.155, .09, .20, .33]); panel(d, "c", -.50); forest(d, "macro_f1", "type", a, "meteorite", "Type macro-F1", (.2, .48)); d.set_title("Per meteorite", loc="left")
g = fig.add_axes([.41, .09, .20, .33]); forest(g, "accuracy", "type", ai, "image", "Type accuracy (%)", (33, 55)); g.set_yticklabels([]); g.set_title("Per image", loc="left")
h = fig.add_axes([.775, .09, .205, .33]); panel(h, "d", -.60)
S = pd.read_csv(AN / "reliability/meteorite_disjoint_shared_falls.csv"); F = pd.read_csv(AN / "reliability/accuracy_by_training_falls.csv"); F = F[(F.model == "Swin, whole image") & (F.level == "fine")].set_index("training_falls"); S = S[S.level == "fine"].set_index("images_of")
rows = [("Fall also in training", S.loc["fall also in training"], AQUA), ("New fall", S.loc["new fall"], AQUA), ("30 or more falls (CM2)", F.loc[">=30 falls"], ORANGE), ("10–29 falls (13 types)", F.loc["10-29 falls"], ORANGE), ("Under 10 falls (18 types)", F.loc["<10 falls"], ORANGE)]
for y, (n, r, c) in zip([5.1, 4.1, 2.3, 1.3, .3], rows): h.barh(y, r.accuracy * 100, .62, color=c); h.errorbar(r.accuracy * 100, y, xerr=[[100 * (r.accuracy - r.low)], [100 * (r.high - r.accuracy)]], **e); h.text(r.high * 100 + 2, y, f"{r.accuracy*100:.0f}", va="center", fontsize=6.5)
h.set_yticks([5.1, 4.1, 2.3, 1.3, .3], [x[0] for x in rows]); h.set_ylim(-.3, 6.4); h.set_xlim(0, 108); h.set_xlabel("Type accuracy per image (%)"); grid(h, "x"); h.tick_params(axis="y", length=0); h.text(1.5, 5.72, "Meteorite-disjoint split, patches", fontsize=6.3, color=INK2); h.text(1.5, 2.92, "Unseen falls, by falls in training", fontsize=6.3, color=INK2)
fig.savefig(OUT8 / "Fig3_performance.pdf"); fig.savefig(OUT8 / "Fig3_performance.png", dpi=400); plt.close(fig); print("saved", OUT8 / "Fig3_performance")
