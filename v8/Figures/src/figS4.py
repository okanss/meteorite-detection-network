"""Supplementary Fig. 4 of manuscript v8: the v7 figure plus the v8 combination (VLM features of the VLM fine-tuned on each split + whole-image Swin) in panel b.
Copy of the S4 part of Revision_v7/Figures/src/figS.py; the v8 row reads Revision_v8/Experiments/analysis_v8/v8_Confirmation_Results.csv
(per meteorite = mean probability over its images, fixed in the v8 protocol; the v7 rows use the way chosen on the validation falls). Output: Revision_v8/Figures."""
import sys
from pathlib import Path
V8 = Path(__file__).resolve().parents[2]; V7 = V8.parent / ("Revision_v7" if (V8.parent / "Revision_v7").exists() else "v7")   # local folder, or v7/ in the GitHub repository
sys.path.insert(0, str(V7 / "Figures/src"))
from common_fig import *  # noqa: E402
CR = pd.read_csv(V8 / "Experiments/analysis_v8/v8_Confirmation_Results.csv"); CR = CR[CR.system == "chosen"]; OUT8 = V8 / "Figures"
# S4 light type and combined models
I = pd.read_csv(AN / "reliability/accuracy_by_light.csv"); I = I[(I.model == "Swin, whole image") & (I["set"] == "same meteorites, all three lights")]; K = pd.read_csv(AN / "stats/Combined_Three_Splits.csv"); e = dict(fmt="none", ecolor=INK, elinewidth=.7, capsize=1.8, capthick=.7)
fig = plt.figure(figsize=(180 * MM, 72 * MM)); a = fig.add_axes([.07, .14, .30, .72]); panel(a, "a", -.1)
for j, (lv, col, nm) in enumerate((("coarse", BLUE, "Broad group"), ("fine", ORANGE, "Type"))):
    d = I[I.level == lv].set_index("light").loc[["PPL", "XPL", "RL"]]; x = np.arange(3) + (j - .5) * .36; a.bar(x, d.accuracy * 100, .33, color=col, label=nm); a.errorbar(x, d.accuracy * 100, [(d.accuracy - d.low) * 100, (d.high - d.accuracy) * 100], **e)
    for p, (_, r) in zip(x, d.iterrows()): a.text(p, r.high * 100 + 1.5, f"{r.accuracy*100:.0f}", ha="center", fontsize=6.3)
a.set_xticks(range(3), ["PPL", "XPL", "RL"]); a.set_ylim(0, 112); a.set_yticks(range(0, 101, 20)); a.set_ylabel("Accuracy (%)"); a.set_title("Same meteorites under three illuminations", loc="left", pad=10); a.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.09)); grid(a); a.tick_params(axis="x", length=0)
NM = {"densenet": "DenseNet121", "swin_patch": "Swin, patches", "swin_whole": "Swin, whole image", "swin_improved": "Swin, balanced", "combined": "Models combined", "combined_with_balanced": "Combined, with balanced Swin", "v8": "VLM features + Swin"}
for j, (lv, col, nm, xl) in enumerate((("group", BLUE, "Broad group accuracy (%)", (76, 94)), ("type", ORANGE, "Type accuracy (%)", (40, 62)))):
    a = fig.add_axes([.60 + j * .205, .14, .18, .72]); d = K[K.level == lv].set_index("system"); y = np.arange(7)[::-1]
    c8 = CR[(CR.level == lv) & (CR.unit == "meteorite") & (CR.split == "three-split average")].iloc[0]; d.loc["v8", ["accuracy", "accuracy_low", "accuracy_high"]] = c8[["accuracy", "accuracy_low", "accuracy_high"]].values   # v8, mean probability per meteorite
    if j == 0: panel(a, "b", -.95)
    for p, s in zip(y, NM): r = d.loc[s]; a.plot([r.accuracy_low * 100, r.accuracy_high * 100], [p, p], color=col, lw=1.4, solid_capstyle="round"); a.plot(r.accuracy * 100, p, "o", color=col, ms=5, mec="white", mew=.6); a.text(r.accuracy * 100, p + .2, f"{r.accuracy*100:.1f}", ha="center", va="bottom", fontsize=6.2)
    a.set_yticks(y, list(NM.values()) if j == 0 else [""] * 7); a.set_ylim(-.5, 6.7); a.set_xlim(*xl); a.set_xlabel(nm); grid(a, "x"); a.tick_params(axis="y", length=0)
    if j == 0: a.set_title("Per meteorite, unseen falls", loc="left", pad=10)
fig.savefig(OUT8 / "FigS4_light_combined.pdf"); fig.savefig(OUT8 / "FigS4_light_combined.png", dpi=400); plt.close(fig); print("saved", OUT8 / "FigS4_light_combined")
