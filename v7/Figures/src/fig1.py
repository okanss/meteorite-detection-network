"""Fig. 1: collection workflow, one field of view under three illuminations, types with images and falls."""
from common_fig import *
from matplotlib.patches import FancyBboxPatch
from PIL import Image
M = D.M[D.M.subset == "min50"]
fig = plt.figure(figsize=(180 * MM, 160 * MM))
ax = fig.add_axes([.02, .875, .96, .095]); ax.set_xlim(0, 100); ax.set_ylim(0, 10); ax.axis("off"); panel(ax, "a", .005, .96)
n_all, met_all = len(D.M), D.M.meteorite_id.nunique()
steps = [("23,175", "records in NASA's Antarctic\nMeteorite Classification Database"), (f"{n_all:,}", f"distinct thin-section images\nof {met_all:,} meteorites, 173 types"), (f"{len(M):,}", f"images of {M.meteorite_id.nunique():,} meteorites in\n{M.fine_label.nunique()} types with at least 50 images"), (f"{M.fall_group_id.nunique()}", "falls (pairing groups), the unit\nkept apart in the main splits")]
for i, (a, b) in enumerate(steps):
    x = 1 + i * 25; ax.add_patch(FancyBboxPatch((x, .6), 21.5, 8, boxstyle="round,pad=0,rounding_size=.6", fc="#f4f7fb", ec=BLUE, lw=.6)); ax.text(x + 10.75, 6.5, a, ha="center", va="center", fontsize=10, fontweight="bold"); ax.text(x + 10.75, 3, b, ha="center", va="center", fontsize=6.2, color=INK2, linespacing=1.25)
    if i < 3:
        ax.annotate("", (x + 24.7, 4.6), (x + 21.9, 4.6), arrowprops=dict(arrowstyle="-|>", lw=.8, color=INK2, mutation_scale=7))
for i, (f, t) in enumerate((("DOM10350_2pt5x_ppl.jpg", "Plane-polarized light (PPL)"), ("DOM10350_2pt5x_xpl.jpg", "Cross-polarized light (XPL)"), ("DOM10350_2pt5x_rl.jpg", "Reflected light (RL)"))):
    a = fig.add_axes([.03 + i * .327, .615, .31, .225]); a.imshow(Image.open(SRC / f)); a.set_xticks([]); a.set_yticks([]); a.set_title(t, pad=3)
    for s in a.spines.values(): s.set_visible(False)
    if i == 0: panel(a, "b", -.02, 1.02)
t = M.groupby(["coarse_label", "fine_label"]).agg(images=("meteorite_id", "size"), falls=("fall_group_id", "nunique")); t["largest"] = M.groupby(["coarse_label", "fine_label"]).fall_group_id.agg(lambda s: s.value_counts().iloc[0])
rows = []
for g in GROUPS: rows += [(g, f, *r) for f, r in t.loc[g].sort_values("images", ascending=False).iterrows()]
pos, y, last = [], 0, None
for r in rows:
    if last and r[0] != last: y += 1.1
    pos.append(y); y += 1; last = r[0]
ax = fig.add_axes([.07, .205, .915, .36]); panel(ax, "c", -.045, 1.02)
im = np.array([r[2] for r in rows]); big = np.array([r[4] for r in rows])
ax.bar(pos, big, .72, color=ORANGE, label="Images of the type's largest fall"); ax.bar(pos, im - big, .72, bottom=big, color=BLUE, label="Images of all its other falls")
for p, r in zip(pos, rows): ax.text(p, r[2] + 14, f"{r[3]}", ha="center", va="bottom", fontsize=5.8, color=INK2)
ax.set_xticks(pos, [short(r[1]) for r in rows], rotation=90); ax.set_ylabel("Thin-section images"); ax.set_xlim(-.8, pos[-1] + .8); ax.set_ylim(0, 1180); grid(ax); ax.tick_params(axis="x", length=0)
ax.legend(loc="upper right", title="Number above a bar: falls of that type", title_fontsize=6.5, alignment="left", frameon=True, facecolor="white", edgecolor="none", framealpha=1)
for g in GROUPS:
    p = [q for q, r in zip(pos, rows) if r[0] == g]; ax.plot([p[0] - .4, p[-1] + .4], [-.345] * 2, color=INK2, lw=.6, transform=ax.get_xaxis_transform(), clip_on=False); ax.text(np.mean(p), -.365, {"Carbonaceous Chondrites": "Carbonaceous chondrites", "Ordinary Chondrites": "Ordinary chondrites", "Enstatite Chondrites": "Enstatite\nchondrites", "Stony Irons": "Stony\nirons"}.get(g, g), ha="center", va="top", fontsize=6.8, transform=ax.get_xaxis_transform())
save(fig, "Fig1_dataset")
