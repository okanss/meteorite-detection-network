"""Fig. 4 (v9): printed labels and image encoding. Panels a-d: the v7 figure (v7/Figures/src/fig4.py), unchanged data (v7 masks; the example's mask is identical
in the revised set, checked below). Panel e: v9 matched comparison labels covered - visible (B2). Panel f: classifiers that see only the mask or file properties."""
import sys
from common_v9 import *
sys.path.insert(0, str(V7 / "Figures/src"))
import common_fig as v7  # noqa: E402
import cv2, hashlib, importlib.util  # noqa: E402
ev7, EXP7, AN7, SRC7 = v7.ev, v7.EXP, v7.AN, v7.SRC
s_ = importlib.util.spec_from_file_location("mk", EXP7 / "scripts/04_make_masked_images.py"); mk = importlib.util.module_from_spec(s_); s_.loader.exec_module(mk)
f = "DOM10350_2pt5x_xpl.jpg"; img = cv2.imread(str(SRC7 / f)); m = cv2.imread(str(EXP7 / "annotation_masks_final/masks" / (Path(f).stem + ".png")), 0); col = np.median(img[m == 0], axis=0).astype(np.uint8)
assert (m == cv2.imread(str(V9 / "Annotation_Validation/Corrected_Annotation_Masks/masks" / (Path(f).stem + ".png")), 0)).all()      # the revised mask of this image is the same
E_ = pd.read_csv(EXP7 / "annotation_masks_final/annotation_elements.csv", keep_default_na=False); E_ = E_[(E_.image_id == f) & (E_.kind != "rejected")]; B_ = [(int(r.x), int(r.y), int(r.w), int(r.h)) for r in E_.itertuples()]; idb = [(int(r.x), int(r.y), int(r.w), int(r.h)) for r in E_.itertuples() if r.kind in ("sample_id", "other_text", "label_geometry")]
seed = int(hashlib.sha256(f.encode()).hexdigest()[:8], 16)
V = [("Original", img), ("Number covered", mk.fill(img, mk.boxes_mask(img.shape, idb), col)), ("All labels covered", mk.fill(img, m, col)), ("Random areas covered", mk.fill(img, mk.boxes_mask(img.shape, mk.random_boxes(img.shape, B_, m > 0, seed)), col)), ("Labels only", mk.fill(img, 255 - m, col))]
F = Fig(180, 164); F.letter(4, 6.5, "a")
for i, (t, v) in enumerate(V):
    a = F.ax(4 + i * 35, 9, 32.5, 24.4); a.imshow(cv2.cvtColor(v, cv2.COLOR_BGR2RGB), aspect="auto"); a.axis("off"); a.set_title(t, fontsize=7, pad=2.5)
R = v7.results(); im = R[(R.unit == "image") & (R.level == "type")].set_index("run"); W = pd.read_csv(AN7 / "swin_resave_check/scores.csv"); W = W[W.level == "fine"].set_index(["model", "images"])


def bars(ax, rows, c):
    y = np.arange(len(rows))[::-1]
    for k, (n, r) in zip(y, rows): v = tri(r); ax.barh(k, v[0], .66, color=c); ax.errorbar(v[0], k, xerr=[[v[0] - v[1]], [v[2] - v[0]]], **E); ax.text(v[2] + 2, k, f"{v[0]:.0f}", va="center", fontsize=6.5)
    ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(0, 108); ax.set_xticks(range(0, 101, 25)); ax.set_xlabel("Type accuracy per image (%)"); grid(ax, "x"); ax.tick_params(axis="y", length=0)


F.letter(4, 43, "b", "VLM, image-level split"); bars(F.ax(25, 47, 32, 48), [("Original", im.loc["V2_orig"]), ("Only re-saved", im.loc["VA_testq95_test"]), ("Random areas\ncovered", im.loc["VA_testrandom_test"]), ("Number covered", im.loc["VA_testid_test"]), ("All labels\ncovered", im.loc["VA_testmask_test"]), ("Labels only", im.loc["VA_testannot_test"])], ORANGE)
F.letter(63, 43, "c", "Swin, image-level split"); bars(F.ax(85, 47, 32, 48), [("Original", W.loc[("e30", "orig")]), ("Re-saved, full\ncolor detail", W.loc[("e30", "q95_444")]), ("Only re-saved", W.loc[("e30", "q95")]), ("Random areas\ncovered", W.loc[("e30", "random_mask")]), ("All labels\ncovered", W.loc[("e30", "mask_all")])], BLUE)
F.letter(123, 43, "d", "Swin, unseen falls (split 1)"); bars(F.ax(145, 47, 32, 48), [("Original", im.loc["S_E2_orig_B0"]), ("Number covered", im.loc["S_E3_maskid_B0"]), ("Scale bar\ncovered", im.loc["S_E4_maskscale_B0"]), ("All labels\ncovered", im.loc["S_E5_masked_B0"]), ("Random areas\ncovered", im.loc["S_E8_random_B0"]), ("Labels only", im.loc["S_E7_annot_B0"])], BLUE)
# ---------------------------------------------------------------- e matched comparison
X = pd.read_csv(SA / "v9_Statistical_Comparisons.csv"); X = X[X.comparison.str.endswith("labels covered - labels visible") & (X.metric == "accuracy")].set_index(["comparison", "level", "unit"]); F.letter(4, 108, "e", "Swin retrained: labels covered minus labels visible, same encoding")
for j, lev in enumerate(("group", "type")):
    ax = F.ax(46 + j * 30, 116, 27, 38); y = 0; tk = []
    for st, name in (("image-level", "Image-level"), ("meteorite-disjoint", "Meteorite-\ndisjoint"), ("fall-disjoint", "Fall-disjoint")):
        for u in UNITS: y -= 1; r = X.loc[(f"{st}: labels covered - labels visible", lev, u)]; dot(ax, [r.difference * 100, r.low_unadjusted * 100, r.high_unadjusted * 100], y, COL[lev], ms=4.4); tk.append((y, UL[u]))
        if j == 0: ax.text(-1.5, y + 1, name, transform=ax.get_yaxis_transform(), fontsize=6.6, fontweight="bold", va="center")
        y -= .6
    ax.axvline(0, color=INK2, lw=.6, zorder=1); ax.set_yticks([t[0] for t in tk], [t[1] for t in tk] if j == 0 else []); ax.set_ylim(y + .1, -.4); ax.set_xlim(-4.2, 4.2); ax.set_xticks([-4, -2, 0, 2, 4], ["−4", "−2", "0", "2", "4"]); ax.tick_params(axis="y", length=0); grid(ax, "x"); ax.set_xlabel("Points"); ax.set_title(lev.capitalize() + " accuracy", fontsize=6.8, pad=3)
# ---------------------------------------------------------------- f mask-only and file-only classifiers
Q = pd.read_csv(V9 / "Annotation_Validation/Mask_Only_Classification_Results.csv"); Q["split"] = Q.split.astype(str); Q = Q[(Q.unit == "meteorite") & Q.source.str.startswith("v9_07")]; T1 = pd.read_csv(SA / "v9_B1_Principal_Results.csv"); T1 = T1[(T1.model == "swin") & (T1.unit == "meteorite")]
F.letter(111, 108, "f", "Label position or file properties alone"); ax = F.ax(140, 116, 36, 38); rows = [("Most frequent\nin training", "majority of training falls", None), ("Mask shape\nand position", "mask", "v9_corrected"), ("File properties", "file", None), ("Swin, labels\ncovered", None, None)]
for i, (n, ft, ms) in enumerate(rows):
    for k, lev in enumerate(("group", "type")):
        y = -i - (k - .5) * .38
        if ft: q = Q[(Q.features == ft) & (Q.level == lev) & (Q.masks.isna() if ms is None else Q.masks == ms)].set_index("split").accuracy * 100; mean, sp = q["mean of 3"], [q[s] for s in "123"]
        else: mean = T1[(T1.summary == "three-split mean") & (T1.level == lev)].accuracy.iloc[0] * 100; sp = list(T1[(T1.summary == "split, mean over seeds") & (T1.level == lev)].accuracy * 100)
        assert abs(np.mean(sp) - mean) < .01, (n, lev, sp, mean); ax.barh(y, mean, .34, color=COL[lev], label=lev.capitalize() if i == 0 else None); ax.plot(sp, [y] * 3, "|", color=INK, ms=4, mew=.7); ax.text(max(sp) + 2.5, y, f"{mean:.0f}", va="center", fontsize=6.3)
ax.set_yticks([-i for i in range(4)], [r[0] for r in rows]); ax.set_xlim(0, 100); ax.set_xticks(range(0, 101, 25)); ax.set_xlabel("Accuracy per meteorite (%)"); ax.tick_params(axis="y", length=0); grid(ax, "x"); ax.legend(loc="lower left", bbox_to_anchor=(0, .985), ncol=2, handlelength=1, columnspacing=1, borderaxespad=0)
F.save("Fig4_labels_encoding")
