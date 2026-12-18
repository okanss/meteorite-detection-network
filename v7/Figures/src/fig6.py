"""Fig. 6: KernelSHAP on test images of unseen falls (model trained on images with covered labels, group head)."""
from common_fig import *
import cv2
s_ = importlib.util.spec_from_file_location("mk", EXP / "scripts/04_make_masked_images.py"); mk = importlib.util.module_from_spec(s_); s_.loader.exec_module(mk)
A = RUNS / "X_shap_B0"; P = pd.read_csv(A / "shap_per_image.csv"); P = P[(P.model == "masked") & (P["head"] == "coarse")].set_index("image_id")
ids = ["QUE93607ppl.jpg", "EET83322ppl.JPG", "LEW87006ppl.jpg", "LAR06512MESO_5x_xpl.jpg"]; DIV = mpl.colors.LinearSegmentedColormap.from_list("d", [BLUE, "#f3f3f3", ORANGE])
fig = plt.figure(figsize=(180 * MM, 120 * MM))
for k, i in enumerate(ids):
    img = cv2.imread(str(SRC / i)); m = cv2.imread(str(EXP / "annotation_masks_final/masks" / (Path(i).stem + ".png")), 0); rgb = cv2.cvtColor(mk.fill(img, m, np.median(img[m == 0], axis=0).astype(np.uint8)), cv2.COLOR_BGR2RGB); z = np.load(A / "attr" / (Path(i).stem + ".npz")); s = z["segments"]; v = z["masked|coarse"]; r = P.loc[i]; H, W_ = rgb.shape[:2]
    s = cv2.resize(s.astype(np.int16), (W_, H), interpolation=cv2.INTER_NEAREST); mp = v[s] if s.max() < len(v) else v[s - s.min()]; lim = np.abs(v).max()
    x = .035 + k * .243; a = fig.add_axes([x, .715, .225, .20]); a.imshow(rgb); a.axis("off"); mt = D.M.meteorite_id[i]; mt = re.sub(r"^([A-Z]+)(\d+)$", r"\1 \2", mt) if (re := __import__("re")) else mt
    a.set_title(f"{mt}, {D.M.fine_label[i].replace(' Chondrite', '')}\n" + (f"group correct ({SHORT[r.pred].lower()}, {r.prob:.2f})" if r.correct else f"group wrong ({SHORT[r.pred].lower()}, {r.prob:.2f})"), fontsize=6.6, pad=3, color=INK)
    if k == 0: panel(a, "a", .0, 1.10)
    b = fig.add_axes([x, .50, .225, .20]); gr = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); b.imshow(gr, cmap="gray", vmin=0, vmax=255); q = b.imshow(mp, cmap=DIV, vmin=-lim, vmax=lim, alpha=.62); b.contour(s, levels=np.arange(s.min() + .5, s.max()), colors="white", linewidths=.25); b.axis("off")
cb = fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(-1, 1), DIV), cax=fig.add_axes([.36, .462, .28, .012]), orientation="horizontal"); cb.set_ticks([-1, 0, 1], labels=["lowers the group's probability", "0", "raises it"]); cb.outline.set_visible(False); cb.ax.tick_params(length=0, pad=1.5, labelsize=6.3)
S = pd.read_csv(A / "shap_summary.csv").set_index(["model", "head"]); e = dict(fmt="none", ecolor=INK, elinewidth=.7, capsize=1.8, capthick=.7); raw = pd.read_csv(A / "shap_per_image.csv"); raw["fall"] = raw.image_id.map(D.M.fall_group_id); rng = np.random.default_rng(0)


def mean_ci(d, col):
    g = d.groupby("fall")[col].agg(["sum", "size"]); W = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), 10000); b = (W @ g["sum"].values) / (W @ g["size"].values); return d[col].mean(), *np.percentile(b, [2.5, 97.5])


out = []
for j, (met, tt, lab) in enumerate((("deletion", "Deletion (lower is better)", "b"), ("insertion", "Insertion (higher is better)", "c"))):
    ax = fig.add_axes([.07 + j * .325, .10, .24, .27]); panel(ax, lab, -.12)
    for q, (hd, nm) in enumerate((("coarse", "Group"), ("fine", "Type"))):
        d = raw[(raw.model == "masked") & (raw["head"] == hd)]
        for w, (c_, col, l) in enumerate(((f"{met}_auc", BLUE, "SHAP order"), (f"{met}_auc_random", LIGHT, "Random order"))):
            mu, lo, hi = mean_ci(d, c_); out.append((met, nm, l, mu, lo, hi)); ax.bar(q + (w - .5) * .36, mu, .33, color=col, label=l if q == 0 else None); ax.errorbar(q + (w - .5) * .36, mu, [[mu - lo], [hi - mu]], **e); ax.text(q + (w - .5) * .36, hi + .02, f"{mu:.2f}", ha="center", fontsize=6.4)
    ax.set_xticks([0, 1], ["Group", "Type"]); ax.set_ylim(0, 1.02); ax.set_ylabel("Area under the curve" if j == 0 else ""); ax.set_title(tt, loc="left"); grid(ax); ax.tick_params(axis="x", length=0)
    if j == 0: ax.legend(loc="upper right", handlelength=1.1)
ax = fig.add_axes([.755, .10, .23, .27]); panel(ax, "d", -.12); ar = None
for q, (hd, nm) in enumerate((("coarse", "Group"), ("fine", "Type"))):
    for w, (md, col, l) in enumerate((("orig", ORANGE, "Labels visible"), ("masked", BLUE, "Labels covered"))):
        d = raw[(raw.model == md) & (raw["head"] == hd)]; mu, lo, hi = [100 * t for t in mean_ci(d, "annotation_attr_share")]; out.append(("label_share", nm, l, mu, lo, hi)); ar = 100 * d.annotation_area_share.mean(); ax.bar(q + (w - .5) * .36, mu, .33, color=col, label=l if q == 0 else None); ax.errorbar(q + (w - .5) * .36, mu, [[mu - lo], [hi - mu]], **e); ax.text(q + (w - .5) * .36, .35, f"{mu:.1f}", ha="center", fontsize=6.4, color="white")
ax.axhline(ar, color=INK2, lw=.7, ls=(0, (3, 2))); ax.text(1.48, ar + .12, f"area of the labels, {ar:.1f}%", ha="right", va="bottom", fontsize=6); ax.set_xticks([0, 1], ["Group", "Type"]); ax.set_ylim(0, 8.6); ax.set_title("Attribution on the labels (%)", loc="left"); grid(ax); ax.tick_params(axis="x", length=0); ax.legend(loc="upper right", handlelength=1.1)
pd.DataFrame(out, columns=["measure", "head", "condition", "mean", "low", "high"]).round(4).to_csv(AN / "reliability/shap_with_intervals.csv", index=False)
save(fig, "Fig6_shap")
