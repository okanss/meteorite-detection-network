"""Fig. 3 (v9): sample dependence and classification of unseen falls. Sources: v9_B1/B2/B3/B7 tables, v9_posthoc_Split_Gap/Exposure_Subset, and for the models
that were not retrained in v9 the re-analysis of the saved v7/v8 predictions (Fall_Balanced_Results.csv)."""
from common_v9 import *
F = Fig(180, 158)
# ---------------------------------------------------------------- a matched preprocessing
B2 = pd.read_csv(SA / "v9_B2_Matched_Preprocessing.csv").set_index(["split_type", "images", "level", "unit"])
F.letter(4, 6, "a", "Same model and image encoding, three ways to divide the images"); ST = [("image-level", "Image-level", "one split"), ("meteorite-disjoint", "Meteorite-disjoint", "mean of three splits"), ("fall-disjoint", "Fall-disjoint", "mean of three splits")]
for j, (lev, x0, lim) in enumerate((("group", 49, (70, 100)), ("type", 91, (35, 85)))):
    ax = F.ax(x0, 13, 36, 56); y = 0; ticks = []
    for st, name, sub in ST:
        for u in UNITS:
            y -= 1; dot(ax, tri(B2.loc[(st, "mask444", lev, u)]), y + .17, COL[lev]); dot(ax, tri(B2.loc[(st, "orig444", lev, u)]), y - .17, COL[lev], fill=False, lw=.8, ms=3.6); ticks.append((y, UL[u]))
            ax.text(lim[1] + (lim[1] - lim[0]) * .015, y + .02, f"{B2.loc[(st, 'mask444', lev, u)].accuracy*100:.0f}", fontsize=6.3, va="center", ha="left")
        if j == 0: ax.text(-1.22, y + 1.32, name, transform=ax.get_yaxis_transform(), fontsize=6.8, fontweight="bold", va="center"); ax.text(-1.22, y + .72, sub, transform=ax.get_yaxis_transform(), fontsize=5.8, color=INK2, va="center")
        y -= .7
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks] if j == 0 else []); ax.set_ylim(y + .1, -.4); ax.set_xlim(*lim); ax.tick_params(axis="y", length=0); grid(ax, "x"); ax.set_xlabel(("Group" if j == 0 else "Type") + " accuracy (%)")
h = [plt.Line2D([], [], marker="o", color=INK2, ms=5, mec="white", lw=1.4), plt.Line2D([], [], marker="o", color=INK2, mfc="white", mec=INK2, ms=3.6, mew=1.1, lw=.8)]
ax.legend(h, ["Labels covered (value at right)", "Labels visible"], loc="lower left", bbox_to_anchor=(-1.17, .995), ncol=2, columnspacing=1.2, handlelength=1.6, borderaxespad=0)
# ---------------------------------------------------------------- b where the gap comes from (post hoc)
G = pd.read_csv(SA / "v9_posthoc_Split_Gap.csv").set_index(["split_type", "test_images_of"]); F.letter(137, 6, "b", "Test images by size of their fall"); ax = F.ax(147, 18, 31, 47)
cats = [("falls of 1-9 images", "1–9"), ("falls of 10-30 images", "10–30"), ("falls of 31 or more images, without MIL03377", "31–134"), ("MIL03377 only", "1,010")]
for k, (st, c, lab) in enumerate((("image-level", GRAY, "Image-level"), ("fall-disjoint", ORANGE, "Fall-disjoint"))):
    for i, (cat, _) in enumerate(cats):
        r = G.loc[(st, cat)]; x = i + (k - .5) * .4
        if r.images_pooled == 0: ax.text(x, 2, "not tested", rotation=90, fontsize=5.8, ha="center", va="bottom", color=INK2); continue
        ax.bar(x, r.type_accuracy * 100, .37, color=c, label=lab if i == 0 else None)
        if np.isfinite(r.low): ax.errorbar(x, r.type_accuracy * 100, [[(r.type_accuracy - r.low) * 100], [(r.high - r.type_accuracy) * 100]], **E)
        ax.text(x, (r.high if np.isfinite(r.high) else r.type_accuracy) * 100 + 1.5, f"{r.type_accuracy*100:.0f}", ha="center", fontsize=6)
ax.set_xticks(range(4), [c[1] for c in cats]); ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 25)); ax.set_ylabel("Type accuracy per image (%)", labelpad=2); ax.set_xlabel("Images of the fall"); ax.tick_params(axis="x", length=0); grid(ax)
ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1.0), ncol=2, columnspacing=.9, handlelength=1, handletextpad=.4, borderaxespad=0)
# ---------------------------------------------------------------- c controlled exposure
B3 = pd.read_csv(SA / "v9_B3_Controlled_Exposure.csv").set_index(["condition", "level", "unit"]); F.letter(4, 87, "c", "One test set, matched training sets"); ax = F.ax(14, 95, 42, 42)
X3 = pd.read_csv(SA / "v9_Statistical_Comparisons.csv"); X3 = X3[X3.family.str.startswith("E ") & (X3.unit == "meteorite") & (X3.metric == "accuracy")].set_index(["comparison", "level"])
for k, lev in enumerate(("group", "type")):
    v = np.array([tri(B3.loc[(c, lev, "meteorite")]) for c in ("C1", "C2", "C3")]); x = np.arange(3) + (k - .5) * .36
    ax.bar(x, v[:, 0], .33, color=COL[lev], label={"group": "Group", "type": "Type"}[lev]); ax.errorbar(x, v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], **E)
    for p, q in zip(x, v): ax.text(p, q[2] + 1.8, f"{q[0]:.0f}", ha="center", fontsize=6.3)
ax.set_xticks(range(3), ["the meteorite\nand its fall", "its fall\nonly", "neither"]); ax.set_xlabel("Training includes", labelpad=2); ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 25)); ax.set_ylabel("Accuracy per meteorite (%)", labelpad=2); ax.tick_params(axis="x", length=0); grid(ax); ax.legend(loc="lower left", bbox_to_anchor=(0, .985), ncol=2, handlelength=1, columnspacing=1, borderaxespad=0)
# ---------------------------------------------------------------- d models on unseen falls
F.letter(62, 87, "d", "Unseen falls, all models: mean of three fall-disjoint splits, per meteorite and fall-balanced")
T1 = pd.read_csv(SA / "v9_B1_Principal_Results.csv"); T1 = T1[T1.summary == "three-split mean"].set_index(["model", "level", "unit"]); B7 = pd.read_csv(SA / "v9_B7_DINOv2.csv"); B7 = B7[B7.split.isna()].set_index(["level", "unit"]); P = pd.read_csv(SA / "Fall_Balanced_Results.csv")
P3 = P[P.split == "mean of three splits"].set_index(["model", "level", "unit"]); P1 = P[P.split == "split 1"].set_index(["model", "level", "unit"])
rows = [("Swin", lambda l, u: T1.loc[("swin", l, u)]), ("Swin, balanced", lambda l, u: T1.loc[("bal", l, u)]), ("DINOv2, frozen", lambda l, u: B7.loc[(l, u)]), None,
        ("Swin", lambda l, u: P3.loc[("swin_whole", l, u)]), ("Swin, balanced", lambda l, u: P3.loc[("swin_balanced", l, u)]), ("Swin, patches", lambda l, u: P3.loc[("swin_patch", l, u)]), ("DenseNet121", lambda l, u: P3.loc[("densenet", l, u)]), ("VLM features + Swin", lambda l, u: P3.loc[("vlm_feat_tuned_swin", l, u)]), ("VLM (split 1 only)", lambda l, u: P1.loc[("vlm_generative", l, u)])]
for j, (lev, m, lab, lim, k) in enumerate((("group", "accuracy", "Group accuracy (%)", (74, 94), 100), ("type", "accuracy", "Type accuracy (%)", (38, 64), 100), ("type", "macro_f1", "Type macro-F1", (.2, .48), 1))):
    ax = F.ax(90 + j * 28.5, 95, 24, 54); y = -.55; tk = []
    for r in rows:
        if r is None: y -= 1.25; continue
        y -= 1; tk.append((y, r[0])); a, b = (tri(r[1](lev, u), m, k) for u in ("meteorite", "fall-balanced meteorite")); fill = "split 1" not in r[0]
        dot(ax, a, y + .17, COL[lev], fill=fill, ms=4.6); ax.plot(b[1:], [y - .19] * 2, color=GRAY, lw=.8, solid_capstyle="round"); ax.plot(b[0], y - .19, "D", color=GRAY, ms=2.6, mec="white", mew=.3)
        ax.text(lim[1] + (lim[1] - lim[0]) * .02, y + .1, f"{a[0]:.0f}" if k == 100 else f"{a[0]:.2f}", fontsize=6.2, va="center")
    ax.set_yticks([t[0] for t in tk], [t[1] for t in tk] if j == 0 else []); ax.set_ylim(y - .6, -.1); ax.set_xlim(*lim); ax.set_xlabel(lab); ax.tick_params(axis="y", length=0); grid(ax, "x"); ax.set_xticks({0: [75, 80, 85, 90], 1: [40, 50, 60], 2: [.2, .3, .4]}[j])
    if j == 0:
        for yy, t in ((-.62, "Revised masks"), (-4.95, "Earlier masks")): ax.text(-1.15, yy, t, transform=ax.get_yaxis_transform(), fontsize=6.5, fontweight="bold", va="center")
h = [plt.Line2D([], [], marker="o", color=INK2, ms=4.6, mec="white", lw=1.4), plt.Line2D([], [], marker="D", color=GRAY, ms=2.6, mec="white", lw=.8)]
ax.legend(h, ["Per meteorite (value at right)", "Fall-balanced"], loc="lower right", bbox_to_anchor=(1.1, .985), ncol=2, columnspacing=1, handlelength=1.6, borderaxespad=0)
F.save("Fig3_sample_dependence")
