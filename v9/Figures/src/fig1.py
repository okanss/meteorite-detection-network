"""Fig. 1: from the database to the benchmark, one field of view under three illuminations, the 32 types with images, recorded falls and the share of the largest fall.
Counts are those of the audited benchmark (5 contradictory images excluded): Dataset_Audit/Dataset_Flow.csv and v7/Split_Manifest.csv."""
from common_v9 import *
from matplotlib.patches import FancyBboxPatch
from PIL import Image
M = pd.read_csv(V7 / "Split_Manifest.csv", dtype=str, keep_default_na=False); B = M[(M.subset == "min50") & (M.excluded_reason == "")]; FL = pd.read_csv(V9 / "Dataset_Audit/Dataset_Flow.csv").set_index("step"); n = lambda v: f"{int(v):,}"
row = lambda k: FL.loc[[i for i in FL.index if i.startswith(k)][0]]; a_, b_, c_ = row("NASA database"), row("distinct image"), row("benchmark files")
assert (len(B), B.meteorite_id.nunique(), B.fall_group_id.nunique()) == tuple(int(c_[k]) for k in ("images", "meteorites", "recorded_falls")) and (len(M), M.meteorite_id.nunique(), M.fall_group_id.nunique()) == tuple(int(b_[k]) for k in ("images", "meteorites", "recorded_falls"))
F = Fig(180, 160)
F.letter(2, 6, "a"); X0, BW, GAP = 5, 37.5, 6.2
steps = [(n(a_.images), "meteorite records in NASA's\nAntarctic database"), (n(b_.images), f"thin-section image files of\n{n(b_.meteorites)} meteorites, {M.fine_label.nunique()} types"), (n(c_.images), f"benchmark images of\n{n(c_.meteorites)} meteorites, {B.fine_label.nunique()} types"), (n(c_.recorded_falls), "recorded falls (catalog pairing\ngroups), kept apart in the splits")]
ax = F.ax(0, 0, 180, 24); ax.set_xlim(0, 180); ax.set_ylim(24, 0); ax.axis("off")
for i, (t, s) in enumerate(steps):
    x = X0 + i * (BW + GAP); ax.add_patch(FancyBboxPatch((x, 8), BW, 14, boxstyle="round,pad=0,rounding_size=1", fc="#f4f7fb", ec=BLUE, lw=.6)); ax.text(x + BW / 2, 11.7, t, ha="center", va="center", fontsize=10, fontweight="bold"); ax.text(x + BW / 2, 17.7, s, ha="center", va="center", fontsize=6.4, color=INK2, linespacing=1.2)
    if i < 3: ax.annotate("", (x + BW + GAP - .7, 15), (x + BW + .7, 15), arrowprops=dict(arrowstyle="-|>", lw=.8, color=INK2, mutation_scale=7))
F.letter(2, 30, "b"); W = 55
for i, (f, t) in enumerate((("DOM10350_2pt5x_ppl.jpg", "Plane-polarized light (PPL)"), ("DOM10350_2pt5x_xpl.jpg", "Cross-polarized light (XPL)"), ("DOM10350_2pt5x_rl.jpg", "Reflected light (RL)"))):
    im = Image.open(V7 / "Figures/src" / f); h = W * im.size[1] / im.size[0]; x = 5 + i * (W + 2.5); a = F.ax(x, 32, W, h); a.imshow(im); a.axis("off"); F.text(x + W / 2, 30, t, ha="center", fontsize=7.2)
t = B.groupby(["coarse_label", "fine_label"]).agg(images=("meteorite_id", "size"), falls=("fall_group_id", "nunique")); t["largest"] = B.groupby(["coarse_label", "fine_label"]).fall_group_id.agg(lambda s: s.value_counts().iloc[0])
rows = [(g, f, *r) for g in GROUPS for f, r in t.loc[g].sort_values("images", ascending=False).iterrows()]; pos, y, last = [], 0, None
for r in rows:
    if last and r[0] != last: y += 1.1
    pos.append(y); y += 1; last = r[0]
top = 32 + h + 7; F.letter(2, top, "c"); ax = F.ax(14, top + 1, 163, 150 - top - 26)
im = np.array([r[2] for r in rows]); big = np.array([r[4] for r in rows])
ax.bar(pos, big, .72, color=ORANGE, label="Images of the type's largest recorded fall"); ax.bar(pos, im - big, .72, bottom=big, color=BLUE, label="Images of its other recorded falls")
for p, r in zip(pos, rows): ax.text(p, r[2] + 14, f"{r[3]}", ha="center", va="bottom", fontsize=6, color=INK2)
ax.set_xticks(pos, [short(r[1]) for r in rows], rotation=90); ax.set_ylabel("Thin-section images"); ax.set_xlim(-.8, pos[-1] + .8); ax.set_ylim(0, 1200); grid(ax); ax.tick_params(axis="x", length=0)
ax.legend(loc="upper right", title="Number above a bar: recorded falls of the type", title_fontsize=6.5, alignment="left", frameon=True, facecolor="white", edgecolor="none", framealpha=1)
yb = 150.5
for g in GROUPS:
    p = [q for q, r in zip(pos, rows) if r[0] == g]; tx = lambda v: 14 + 163 * (v + .8) / (pos[-1] + 1.6); F.f.add_artist(mpl.lines.Line2D([tx(p[0] - .4) / 180, tx(p[-1] + .4) / 180], [1 - yb / 160] * 2, color=INK2, lw=.6)); F.text(tx(np.mean(p)), yb + 3.2, {"Carbonaceous Chondrites": "Carbonaceous chondrites", "Ordinary Chondrites": "Ordinary chondrites", "Enstatite Chondrites": "Enstatite\nchondrites", "Stony Irons": "Stony\nirons"}.get(g, g), ha="center", va="baseline" if "\n" not in {"Enstatite Chondrites": "\n", "Stony Irons": "\n"}.get(g, "") else "center", fontsize=6.8, linespacing=1.05)
F.save("Fig1_dataset")
