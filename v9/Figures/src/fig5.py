"""Fig. 5 (v9): independent training falls, learning curves and sample diversity. Sources: Learning_Curves/*.csv, v9_B6 table, v9_Statistical_Comparisons.csv."""
from common_v9 import *
import shutil
L = pd.read_csv(LC / "Fall_Learning_Curve_Results.csv"); C = pd.read_csv(LC / "v9_posthoc_Subset_Composition.csv"); FR = [.1, .25, .5, .75, 1.0]; F = Fig(180, 122); K = "accuracy_fall-balanced_meteorite"


def curve(ax, x, levs, ylab):
    for lev in levs:
        c = f"{lev}_{K}"; g = L.groupby("fraction_of_training_falls")[[x, c]].mean()
        for r in L.to_dict("records"): ax.plot([r[x]] * 2, [100 * r[f"{c}_low"], 100 * r[f"{c}_high"]], color=COL[lev], lw=.5, alpha=.45)
        ax.plot(L[x], L[c] * 100, "o", color=COL[lev], ms=2.8, mec="white", mew=.3, alpha=.8); ax.plot(g[x], g[c] * 100, color=COL[lev], lw=1.6)
        ax.text(g[x].iloc[-1] * 1.06, g[c].iloc[-1] * 100, {"group": "Group", "type": "Type"}[lev], fontsize=6.8, va="center")
    ax.set_ylim(0, 100); ax.set_ylabel(ylab, labelpad=2); grid(ax); ax.minorticks_off()


F.letter(4, 6, "a", "Training falls"); ax = F.ax(14, 11, 40, 40); curve(ax, "training_falls", ("group", "type"), "Accuracy, fall-balanced (%)"); ax.set_xscale("log"); ax.set_xticks([43, 93, 181, 359], ["43", "93", "181", "359"]); ax.minorticks_off(); ax.set_xlim(36, 560); ax.set_xlabel("Recorded falls in training")
F.letter(64, 6, "b", "Training images"); ax = F.ax(74, 11, 40, 40); curve(ax, "training_images", ("group", "type"), "Accuracy, fall-balanced (%)"); ax.set_xlim(1400, 5200); ax.set_xticks([2000, 3000, 4000], ["2,000", "3,000", "4,000"]); ax.set_xlabel("Images in training")
F.letter(124, 6, "c", "One large fall in every subset"); ax = F.ax(134, 11, 40, 40); m = C.groupby("fraction")[["share_of_training_images_MIL03377", "share_of_test_images_answered_CO3.05", "share_of_test_images_that_are_CO3.05", "training_falls"]].mean() * 100
for k, c, t, yy in (("share_of_training_images_MIL03377", INK2, "MIL 03377 among\ntraining images", 53), ("share_of_test_images_answered_CO3.05", ORANGE, "Test images\nanswered CO3.05", 17.5)):
    ax.plot(m.training_falls / 100, m[k], "-o", color=c, lw=1.6, ms=4, mec="white", mew=.5); ax.text(110, yy, t, fontsize=6.5, va="center", color=INK)
ax.axhline(m["share_of_test_images_that_are_CO3.05"].mean(), color=GRAY, lw=.7, ls=(0, (3, 2))); ax.text(38, -1.2, f"true share {m['share_of_test_images_that_are_CO3.05'].mean():.0f}%", fontsize=6, color=INK2, va="top")
ax.set_xscale("log"); ax.set_xticks([43, 93, 181, 359], ["43", "93", "181", "359"]); ax.minorticks_off(); ax.set_xlim(36, 420); ax.set_ylim(-6, 65); ax.set_yticks([0, 20, 40, 60]); ax.set_ylabel("Share (%)", labelpad=2); ax.set_xlabel("Recorded falls in training"); grid(ax)
F.letter(4, 69, "d", "Rare and common types"); ax = F.ax(14, 74, 40, 38); g = C.groupby("fraction")[["falls_of_rare_types", "falls_of_common_types", "rare_recall_image", "common_type_accuracy_image"]].mean()
nr, nc = int(C.rare_types.iloc[0]), 32 - int(C.rare_types.iloc[0]); assert C.rare_types.nunique() == 1
for r in C.to_dict("records"): ax.plot([r["falls_of_rare_types"]] * 2, [100 * r["rare_recall_image_low"], 100 * r["rare_recall_image_high"]], color=AQUA, lw=.5, alpha=.5)
ax.plot(C.falls_of_rare_types, C.rare_recall_image * 100, "o", color=AQUA, ms=2.8, mec="white", mew=.3); ax.plot(g.falls_of_rare_types, g.rare_recall_image * 100, color=AQUA, lw=1.6); ax.plot(C.falls_of_common_types, C.common_type_accuracy_image * 100, "o", color=ORANGE, ms=2.8, mec="white", mew=.3); ax.plot(g.falls_of_common_types, g.common_type_accuracy_image * 100, color=ORANGE, lw=1.6)
ax.set_xscale("log"); ax.set_xticks([20, 50, 100, 250], ["20", "50", "100", "250"]); ax.minorticks_off(); ax.set_xlim(15, 330); ax.set_ylim(0, 80); ax.set_yticks([0, 20, 40, 60, 80]); ax.set_xlabel("Training falls of these types"); ax.set_ylabel("Images recognized (%)", labelpad=2); grid(ax)
ax.text(18, 72, f"{nc} types with 10 or\nmore training falls", fontsize=6.5, va="center"); ax.text(118, 13, f"{nr} types with\nfewer than 10", fontsize=6.5, va="center")
F.letter(64, 69, "e", "Same number of training images: fewer falls or more falls"); T = pd.read_csv(SA / "v9_B6_Sample_Diversity.csv").set_index(["arm", "level", "unit"]); A, B_ = "A fewer falls, all images", "B more falls, fewer images each"; X = pd.read_csv(SA / "v9_Statistical_Comparisons.csv"); X = X[X.family.str.startswith("D ") & (X.metric == "accuracy")].set_index(["level", "unit"])
ax = F.ax(92, 77, 36, 35); ax2 = F.ax(138, 77, 36, 35); y = 0; tk = []
for lev in ("group", "type"):
    for u in UNITS:
        y -= 1; tk.append((y, UL[u])); a, b = T.loc[(A, lev, u)].accuracy * 100, T.loc[(B_, lev, u)].accuracy * 100; ax.plot([a, b], [y, y], color=LIGHT, lw=2.2, zorder=1); ax.plot(a, y, "o", color="white", mec=COL[lev], mew=1.1, ms=4.6); ax.plot(b, y, "o", color=COL[lev], mec="white", mew=.6, ms=5)
        r = X.loc[(lev, u)]; dot(ax2, [r.difference * 100, r.low_unadjusted * 100, r.high_unadjusted * 100], y, COL[lev]); ax2.text(8.3, y, f"{r.difference*100:+.1f}".replace("-", "−"), fontsize=6.3, va="center", ha="right")
    ax.text(-.70, y + 1, {"group": "Group", "type": "Type"}[lev], transform=ax.get_yaxis_transform(), fontsize=6.8, fontweight="bold", va="center"); y -= .6
for a_ in (ax, ax2): a_.set_ylim(y + .1, -.4); a_.tick_params(axis="y", length=0); grid(a_, "x")
ax.set_yticks([t[0] for t in tk], [t[1] for t in tk]); ax2.set_yticks([]); ax.set_xlim(35, 90); ax.set_xticks([40, 60, 80]); ax.set_xlabel("Accuracy (%)"); ax2.set_xlim(-1.5, 8.5); ax2.set_xticks([0, 2, 4, 6]); ax2.axvline(0, color=INK2, lw=.6); ax2.set_xlabel("Difference (points)")
d6 = __import__("json").loads((SP9 / "v9_splits_report.json").read_text())["diversity"]; fa = sorted(q["training_falls"] for q in d6 if q["strategy"].startswith("A")); fb_ = {q["training_falls"] for q in d6 if q["strategy"].startswith("B")}; assert len(fb_) == 1
ax.legend([plt.Line2D([], [], marker="o", color="white", mec=INK2, mew=1.1, ms=4.6, lw=0), plt.Line2D([], [], marker="o", color=INK2, mec="white", ms=5, lw=0)], [f"{fa[0]}–{fa[-1]} falls, all their images", f"{fb_.pop()} falls, fewer images each"], loc="lower left", bbox_to_anchor=(-.72, .985), ncol=2, columnspacing=1, handletextpad=.1, borderaxespad=0)
F.save("Fig5_learning_curves"); shutil.copyfile(FIG / "Fig5_learning_curves.pdf", LC / "Fall_Learning_Curves.pdf")
