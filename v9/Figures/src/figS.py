"""Supplementary figures of manuscript v9 for the principal models (three fall-disjoint splits x three seeds): training curves, calibration, illumination and combined models.
Earlier figures that are unchanged (design of the Swin model, attribution maps) are copied from v7/Figures."""
from common_v9 import *
import shutil
M_ = (("swin", "Swin"), ("bal", "Balanced Swin")); CL = {"coarse": BLUE, "fine": ORANGE}
# ---------------------------------------------------------------- training curves
F = Fig(180, 72)
for k, (m, t) in enumerate(M_):
    x = 14 + k * 86; F.letter(x - 11, 6, "ab"[k], t); a = F.ax(x, 9, 76, 52)
    for i, (s, z) in enumerate([(s, z) for s in (1, 2, 3) for z in (42, 43, 44)]):
        h = pd.read_csv(RUNS / f"B1_{m}_s{s}_seed{z}/training_history.csv"); assert len(h) == 20
        for c in ("coarse", "fine"):
            n = {"coarse": "Broad group", "fine": "Type"}[c]; a.plot(h.epoch, h[f"train_{c}_acc"] * 100, color=CL[c], lw=.6, ls=(0, (3, 2)), alpha=.8, label=f"{n}, training" if i == 0 else None); a.plot(h.epoch, h[f"val_{c}_acc"] * 100, color=CL[c], lw=.9, label=f"{n}, validation falls" if i == 0 else None)
    a.set_xlim(1, 20); a.set_ylim(0, 100); a.set_xticks([1, 5, 10, 15, 20]); a.set_xlabel("Epoch"); a.set_ylabel("Accuracy per image (%)"); grid(a)
    if k == 0: a.legend(loc="lower right")
F.save("FigS_training")
# ---------------------------------------------------------------- calibration
R = pd.read_csv(SA / "v9_Reliability_Bins.csv"); F = Fig(180, 56)
for j, (m, lv) in enumerate([(m, l) for m in ("Swin", "balanced Swin") for l in ("group", "type")]):
    x = 11 + j * 43.5; F.letter(x - 9, 6, "abcd"[j], f"{'Swin' if m == 'Swin' else 'Balanced Swin'}, {'broad group' if lv == 'group' else 'type'}"); a = F.ax(x, 9, 35, 36); a.plot([0, 100], [0, 100], color=GRAY, lw=.6, ls=(0, (3, 2)))
    for t, c, n in (("before", GRAY, "Before scaling"), ("after", COL[lv], "After scaling")):
        q = R[(R.model == m) & (R.level == lv) & (R.temperature == t) & (R.predictions >= 60)]; a.plot(q.mean_confidence * 100, q.accuracy * 100, "-o", color=c, ms=3.6, lw=1.1, mec="white", mew=.4, label=n)
    a.set_xlim(0, 100); a.set_ylim(0, 102); a.set_xticks([0, 50, 100]); a.set_yticks([0, 25, 50, 75, 100]); grid(a); a.set_xlabel("Confidence (%)")
    if j == 0: a.set_ylabel("Correct (%)")
    if j in (0, 1): a.legend(loc="upper left", fontsize=5.8, handlelength=1.4, borderaxespad=.2)
F.save("FigS_calibration")
# ---------------------------------------------------------------- illumination (principal models) and combined models (saved predictions, earlier masks)
I = pd.read_csv(SA / "v9_Illumination.csv"); I = I[I["set"] == "same meteorites"]; K = pd.read_csv(V7 / "Experiments/analysis/stats/Combined_Three_Splits.csv"); C8 = pd.read_csv(V8 / "Experiments/analysis_v8/v8_Confirmation_Results.csv"); C8 = C8[(C8.system == "chosen") & (C8.unit == "meteorite") & (C8.split == "three-split average")]
F = Fig(180, 78); F.letter(2, 6, "a", "Same meteorites under three illuminations"); a = F.ax(13, 17, 60, 50)
for j, lv in enumerate(("group", "type")):
    for k, (m, fill) in enumerate((("Swin", True), ("balanced Swin", False))):
        d = I[(I.level == lv) & (I.model == m)].set_index("light").loc[["PPL", "XPL", "RL"]]; x = np.arange(3) + (k - .5) * .26
        a.vlines(x, d.low * 100, d.high * 100, color=COL[lv], lw=1.4); a.plot(x, d.accuracy * 100, "o", ms=5, color=COL[lv] if fill else "white", mec="white" if fill else COL[lv], mew=.6 if fill else 1.1, zorder=3, label=f"{'Broad group' if lv == 'group' else 'Type'}, {'Swin' if fill else 'balanced Swin'}")
        for p, v in zip(x, d.accuracy): a.text(p + (.09 if k else -.09), v * 100, f"{v*100:.0f}", ha="left" if k else "right", va="center", fontsize=6.2)
a.set_xticks(range(3), ["PPL", "XPL", "RL"]); a.set_xlim(-.5, 2.5); a.set_ylim(20, 100); a.set_ylabel("Accuracy per meteorite and illumination (%)"); grid(a); a.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, .985), columnspacing=1, handletextpad=.3)
F.letter(80, 6, "b", "Combined models, per meteorite (earlier masks)")
NM = {"densenet": "DenseNet121", "swin_patch": "Swin, patches", "swin_whole": "Swin", "swin_improved": "Balanced Swin", "combined": "Models combined", "combined_with_balanced": "Combined, with balanced Swin", "v8": "VLM features + Swin"}
for j, (lv, nm, xl) in enumerate((("group", "Broad-group accuracy (%)", (75, 95)), ("type", "Type accuracy (%)", (40, 64)))):
    a = F.ax(117 + j * 32, 17, 28, 50); d = K[K.level == lv].set_index("system"); d.loc["v8", ["accuracy", "accuracy_low", "accuracy_high"]] = C8[C8.level == lv].iloc[0][["accuracy", "accuracy_low", "accuracy_high"]].values
    for y, s in zip(range(6, -1, -1), NM): dot(a, tri(d.loc[s]), y, COL[lv], text=f"{d.loc[s].accuracy*100:.1f}")
    a.set_yticks(range(6, -1, -1), list(NM.values()) if j == 0 else [""] * 7); a.set_ylim(-.5, 6.8); a.set_xlim(*xl); a.set_xlabel(nm); grid(a, "x"); a.tick_params(axis="y", length=0)
F.save("FigS_illumination_combined")
for a_, b_ in (("FigS2_design", "FigS_design"), ("Fig6_shap", "FigS_attribution")):
    for e in ("pdf", "png"):
        if (V7 / f"Figures/{a_}.{e}").exists(): shutil.copyfile(V7 / f"Figures/{a_}.{e}", FIG / f"{b_}.{e}")
        else: print(f"{b_}.{e} not copied: run ../v7/Figures/src/{'figS' if a_ == 'FigS2_design' else 'fig6'}.py first")
