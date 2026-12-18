"""Fig. 4: burned-in labels. Image variants are made with the functions of Experiments/scripts/04_make_masked_images.py."""
from common_fig import *
import cv2, hashlib, io, zipfile
s_ = importlib.util.spec_from_file_location("mk", EXP / "scripts/04_make_masked_images.py"); mk = importlib.util.module_from_spec(s_); s_.loader.exec_module(mk)
f = "DOM10350_2pt5x_xpl.jpg"; img = cv2.imread(str(SRC / f)); m = cv2.imread(str(EXP / "annotation_masks_final/masks" / (Path(f).stem + ".png")), 0); col = np.median(img[m == 0], axis=0).astype(np.uint8)
E_ = pd.read_csv(EXP / "annotation_masks_final/annotation_elements.csv", keep_default_na=False); E_ = E_[(E_.image_id == f) & (E_.kind != "rejected")]; B_ = [(int(r.x), int(r.y), int(r.w), int(r.h)) for r in E_.itertuples()]; idb = [(int(r.x), int(r.y), int(r.w), int(r.h)) for r in E_.itertuples() if r.kind in ("sample_id", "other_text", "label_geometry")]
seed = int(hashlib.sha256(f.encode()).hexdigest()[:8], 16)
V = [("Original", img), ("Number covered", mk.fill(img, mk.boxes_mask(img.shape, idb), col)), ("All labels covered", mk.fill(img, m, col)), ("Random areas covered", mk.fill(img, mk.boxes_mask(img.shape, mk.random_boxes(img.shape, B_, m > 0, seed)), col)), ("Labels only", mk.fill(img, 255 - m, col))]
fig = plt.figure(figsize=(180 * MM, 112 * MM)); e = dict(fmt="none", ecolor=INK, elinewidth=.7, capsize=1.8, capthick=.7)
for i, (t, v) in enumerate(V):
    a = fig.add_axes([.02 + i * .195, .745, .185, .20]); a.imshow(cv2.cvtColor(v, cv2.COLOR_BGR2RGB)); a.axis("off"); a.set_title(t, fontsize=7, pad=2.5)
    if i == 0: panel(a, "a", .03, 1.02)
R = results(); im = R[(R.unit == "image") & (R.level == "type")].set_index("run"); X = pd.read_csv(AN / "vlm_label_checks_from_drive.csv").set_index("run"); W = pd.read_csv(AN / "swin_resave_check/scores.csv"); W = W[W.level == "fine"].set_index(["model", "images"])
T = lambda r: (r.accuracy * 100, r.accuracy_low * 100, r.accuracy_high * 100)


def bars(ax, rows, c, xmax=108):
    y = np.arange(len(rows))[::-1]
    for k, (n, v) in zip(y, rows):
        ax.barh(k, v[0], .66, color=c)
        if len(v) == 3: ax.errorbar(v[0], k, xerr=[[v[0] - v[1]], [v[2] - v[0]]], **e)
        ax.text((v[2] if len(v) == 3 else v[0]) + 2, k, f"{v[0]:.0f}" + ("" if len(v) == 3 else "*"), va="center", fontsize=6.5)
    ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(0, xmax); ax.set_xticks(range(0, 101, 25)); ax.set_xlabel("Type accuracy per image (%)"); grid(ax, "x"); ax.tick_params(axis="y", length=0)


b = fig.add_axes([.135, .10, .19, .50]); panel(b, "b", -.58, 1.07); b.set_title("VLM, image-level split", loc="left", pad=8)
bars(b, [("Original", T(im.loc["V2_orig"])), ("Only re-saved", T(im.loc["VA_testq95_test"])), ("Random areas\ncovered", T(im.loc["VA_testrandom_test"])), ("Number covered", T(im.loc["VA_testid_test"])), ("All labels\ncovered", T(im.loc["VA_testmask_test"])), ("Labels only", T(im.loc["VA_testannot_test"]))], ORANGE)
c = fig.add_axes([.465, .10, .19, .50]); panel(c, "c", -.58, 1.07); c.set_title("Swin, image-level split", loc="left", pad=8)
bars(c, [("Original", T(W.loc[("e30", "orig")])), ("Re-saved, full\ncolor detail", T(W.loc[("e30", "q95_444")])), ("Only re-saved", T(W.loc[("e30", "q95")])), ("Random areas\ncovered", T(W.loc[("e30", "random_mask")])), ("All labels\ncovered", T(W.loc[("e30", "mask_all")]))], BLUE)
d = fig.add_axes([.795, .10, .19, .50]); panel(d, "d", -.58, 1.07); d.set_title("Swin, unseen falls (split 1)", loc="left", pad=8)
bars(d, [("Original", T(im.loc["S_E2_orig_B0"])), ("Number covered", T(im.loc["S_E3_maskid_B0"])), ("Scale bar\ncovered", T(im.loc["S_E4_maskscale_B0"])), ("All labels\ncovered", T(im.loc["S_E5_masked_B0"])), ("Random areas\ncovered", T(im.loc["S_E8_random_B0"])), ("Labels only", T(im.loc["S_E7_annot_B0"]))], BLUE)
save(fig, "Fig4_labels")
