"""Supplementary figures 1-4."""
from common_fig import *
# S1 training curves
fig, ax = plt.subplots(1, 3, figsize=(180 * MM, 58 * MM)); fig.subplots_adjust(left=.07, right=.985, bottom=.17, top=.86, wspace=.28)
for a, (t, runs) in zip(ax, (("Swin, patches", ["S_E5_masked_B0", "S_E5_masked_B0_seed1", "S_E5_masked_B0_seed2"]), ("Swin, whole image", ["S_resizeA_masked_B0", "I_base_s1", "I_base_s2"]), ("Swin, balanced", ["I_balfull_s0", "I_balfull_s1", "I_balfull_s2"]))):
    for i, r in enumerate(runs):
        h = pd.read_csv(RUNS / r / "training_history.csv")
        for c, col in (("coarse", BLUE), ("fine", ORANGE)):
            a.plot(h.epoch, h[f"train_{c}_acc"] * 100, color=col, lw=.8, ls=(0, (3, 2)), label=f"{'Group' if c == 'coarse' else 'Type'}, training" if i == 0 else None); a.plot(h.epoch, h[f"val_{c}_acc"] * 100, color=col, lw=1.2, label=f"{'Group' if c == 'coarse' else 'Type'}, validation falls" if i == 0 else None)
    a.set_title(t, loc="left"); a.set_xlabel("Epoch"); a.set_ylim(0, 100); a.set_xlim(1, 20); a.set_xticks([1, 5, 10, 15, 20]); grid(a)
ax[0].set_ylabel("Accuracy per patch or image (%)"); ax[0].legend(loc="lower right", fontsize=5.8); [panel(a, l, -.08) for a, l in zip(ax, "abc")]
save(fig, "FigS1_training")
# S2 design choices
S = pd.read_csv(ROOT / "Statistical_Analysis.csv"); S = S[(S.unit == "image") & (S.metric == "accuracy")]; N = [("E design choices (split 1)", "fine head only - both heads", "Type head only instead of two heads"), ("E design choices (split 1)", "group head only - both heads", "Group head only instead of two heads"), ("E design choices (split 1)", "hierarchy loss 0.2 - none", "Hierarchy loss, weight 0.2"), ("E design choices (split 1)", "hierarchy loss 0.5 - none", "Hierarchy loss, weight 0.5"),
    ("E design choices (split 1)", "grey - colour", "Gray images"), ("E design choices (split 1)", "colour-normalised - colour", "Color-normalized images"), ("E design choices (split 1)", "patch-trained on whole images - patches", "Trained on patches, tested on whole images"), ("A models (three splits)", "Swin whole image - Swin patches", "Trained and tested on whole images (three splits)")]
fig = plt.figure(figsize=(180 * MM, 78 * MM))
for k, (lv, t, col) in enumerate((("group", "Broad group", BLUE), ("type", "Type", ORANGE))):
    a = fig.add_axes([.34 + k * .335, .14, .30, .76]); panel(a, "ab"[k], -.02); y = np.arange(len(N))[::-1]
    for p, (f, c, _) in zip(y, N):
        r = S[(S.family == f) & (S.comparison == c) & (S.level == lv)]
        if len(r): r = r.iloc[0]; a.plot([r.low * 100, r.high * 100], [p, p], color=col, lw=1.4, solid_capstyle="round"); a.plot(r.difference * 100, p, "o", color=col, ms=5, mec="white", mew=.6); a.text(r.difference * 100, p + .22, (f"{r.difference*100:+.1f}" if abs(r.difference) >= .0005 else "0.0").replace("-", "−"), ha="center", va="bottom", fontsize=6.2)
        else: a.text(0.4, p, "not applicable", fontsize=6, color=GRAY, va="center")
    a.axvline(0, color=INK2, lw=.7); a.set_ylim(-.6, len(N) - .3); a.set_xlim(-21, 7); a.set_yticks(y, [x[2] for x in N] if k == 0 else [""] * len(N)); a.tick_params(axis="y", length=0); a.set_xlabel("Change in accuracy per image (points)"); a.set_title(t, loc="left"); grid(a, "x")
save(fig, "FigS2_design")
# S3 reliability diagrams (temperature from the validation falls)
fig, ax = plt.subplots(2, 3, figsize=(180 * MM, 118 * MM)); fig.subplots_adjust(left=.07, right=.985, bottom=.09, top=.93, wspace=.25, hspace=.38)
for j, (t, runs) in enumerate((("Swin, patches", st.PATCH), ("Swin, whole image", st.WHOLE), ("Swin, balanced", st.FINAL))):
    for i, (lev, nm) in enumerate((("coarse", "broad group"), ("fine", "type"))):
        a = ax[i, j]; a.plot([0, 100], [0, 100], color=GRAY, lw=.6, ls=(0, (3, 2)))
        for lab, col, scaled in (("Before scaling", LIGHT, False), ("After scaling", BLUE if lev == "coarse" else ORANGE, True)):
            cf, ok = [], []
            for r in runs:
                zt, zv = (np.load(RUNS / r / f"{q}_logits.npz", allow_pickle=True) for q in ("test", "val")); T_ = ev.fit_temperature(zv[f"{lev}_logit_mean"], zv[f"true_{lev}"]) if scaled else 1; P = ev.softmax(zt[f"{lev}_logit_mean"] / T_); cf.append(P.max(1)); ok.append(P.argmax(1) == zt[f"true_{lev}"])
            cf, ok = np.concatenate(cf), np.concatenate(ok); b = np.clip((cf * 10).astype(int), 0, 9); xs = [(cf[b == k].mean() * 100, ok[b == k].mean() * 100) for k in range(10) if (b == k).sum() >= 20]; a.plot(*zip(*xs), "-o", color=GRAY if not scaled else col, ms=3.6, lw=1.1, mec="white", mew=.4, label=lab)
        a.set_title(f"{t}: {nm}", loc="left"); a.set_xlim(0, 100); a.set_ylim(0, 102); grid(a); a.set_xlabel("Confidence (%)" if i else ""); a.set_ylabel("Correct (%)" if j == 0 else ""); panel(a, "abcdef"[i * 3 + j], -.06)
        if j == 0: a.legend(loc="upper left")
save(fig, "FigS3_calibration")
# S4 light type and combined models
I = pd.read_csv(AN / "reliability/accuracy_by_light.csv"); I = I[(I.model == "Swin, whole image") & (I["set"] == "same meteorites, all three lights")]; K = pd.read_csv(AN / "stats/Combined_Three_Splits.csv"); e = dict(fmt="none", ecolor=INK, elinewidth=.7, capsize=1.8, capthick=.7)
fig = plt.figure(figsize=(180 * MM, 66 * MM)); a = fig.add_axes([.07, .14, .30, .72]); panel(a, "a", -.1)
for j, (lv, col, nm) in enumerate((("coarse", BLUE, "Broad group"), ("fine", ORANGE, "Type"))):
    d = I[I.level == lv].set_index("light").loc[["PPL", "XPL", "RL"]]; x = np.arange(3) + (j - .5) * .36; a.bar(x, d.accuracy * 100, .33, color=col, label=nm); a.errorbar(x, d.accuracy * 100, [(d.accuracy - d.low) * 100, (d.high - d.accuracy) * 100], **e)
    for p, (_, r) in zip(x, d.iterrows()): a.text(p, r.high * 100 + 1.5, f"{r.accuracy*100:.0f}", ha="center", fontsize=6.3)
a.set_xticks(range(3), ["PPL", "XPL", "RL"]); a.set_ylim(0, 112); a.set_yticks(range(0, 101, 20)); a.set_ylabel("Accuracy (%)"); a.set_title("Same meteorites under three illuminations", loc="left", pad=10); a.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.09)); grid(a); a.tick_params(axis="x", length=0)
NM = {"densenet": "DenseNet121", "swin_patch": "Swin, patches", "swin_whole": "Swin, whole image", "swin_improved": "Swin, balanced", "combined": "Models combined", "combined_with_balanced": "Combined, with balanced Swin"}
for j, (lv, col, nm, xl) in enumerate((("group", BLUE, "Broad group accuracy (%)", (76, 94)), ("type", ORANGE, "Type accuracy (%)", (40, 62)))):
    a = fig.add_axes([.60 + j * .205, .14, .18, .72]); d = K[K.level == lv].set_index("system"); y = np.arange(6)[::-1]
    if j == 0: panel(a, "b", -.95)
    for p, s in zip(y, NM): r = d.loc[s]; a.plot([r.accuracy_low * 100, r.accuracy_high * 100], [p, p], color=col, lw=1.4, solid_capstyle="round"); a.plot(r.accuracy * 100, p, "o", color=col, ms=5, mec="white", mew=.6); a.text(r.accuracy * 100, p + .2, f"{r.accuracy*100:.1f}", ha="center", va="bottom", fontsize=6.2)
    a.set_yticks(y, list(NM.values()) if j == 0 else [""] * 6); a.set_ylim(-.5, 5.7); a.set_xlim(*xl); a.set_xlabel(nm); grid(a, "x"); a.tick_params(axis="y", length=0)
    if j == 0: a.set_title("Per meteorite, unseen falls", loc="left", pad=10)
save(fig, "FigS4_light_combined")
