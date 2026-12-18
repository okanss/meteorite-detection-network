"""Fig. 2: experimental framework (diagram)."""
from common_fig import *
from matplotlib.patches import FancyBboxPatch, Rectangle
fig = plt.figure(figsize=(180 * MM, 112 * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 180); ax.set_ylim(0, 112); ax.axis("off")


def box(x, y, w, h, title, sub="", ec=BLUE, fc="#f4f7fb", fs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=.7))
    n = sub.count("\n") + 1 if sub else 0; ax.text(x + w / 2, y + h / 2 + (1.45 * n if sub else 0), title, ha="center", va="center", fontsize=fs, fontweight="bold")
    if sub: ax.text(x + w / 2, y + h / 2 - 1.9, sub, ha="center", va="center", fontsize=6.1, color=INK2, linespacing=1.25)


def arrow(x0, y0, x1, y1): ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=.8, color=INK2, mutation_scale=7, shrinkA=0, shrinkB=0))


ax.text(3, 108, "a", fontsize=9, fontweight="bold", va="center"); ax.text(7, 108, "Three ways to divide the images", fontsize=7.5, va="center")
cols = {"tr": "#c9dcf6", "te": ORANGE}
for k, (t, sub, pat) in enumerate((("Image-level split (reference)", "Images of one meteorite fall on both sides", "ttTtTt|tTtt|Ttt"), ("Meteorite-disjoint split", "Paired stones of one fall may be separated", "ttttTT|tttt|TTT"), ("Fall-disjoint split (main)", "All stones of a fall stay together", "tttttt|TTTT|ttt"))):
    x = 7 + k * 58; ax.text(x, 102.2, t, fontsize=7, fontweight="bold"); ax.text(x, 99.2, sub, fontsize=6, color=INK2); xx = x
    for fall, stones in zip(pat.split("|"), ((2, 2, 2), (2, 2), (3,))):
        w = len(fall) * 3.1 + (len(stones) - 1) * .8 + 1.4; ax.add_patch(Rectangle((xx, 89.4), w, 7.2, fc="none", ec=GRAY, lw=.5, ls=(0, (3, 2)))); i, cx = 0, xx + .7
        for s in stones:
            for _ in range(s):
                ax.add_patch(Rectangle((cx + .15, 91.4), 2.8, 3.2, fc=cols["te"] if fall[i] == "T" else cols["tr"], ec="white", lw=.3)); cx += 3.1; i += 1
            cx += .8
        xx += w + 1.6
ax.add_patch(Rectangle((7, 84.4), 2.6, 2.6, fc=cols["tr"], ec="none")); ax.text(10.6, 85.7, "training image", fontsize=6.2, va="center"); ax.add_patch(Rectangle((29, 84.4), 2.6, 2.6, fc=cols["te"], ec="none")); ax.text(32.6, 85.7, "test image", fontsize=6.2, va="center")
ax.add_patch(Rectangle((47, 84.2), 5, 3, fc="none", ec=GRAY, lw=.5, ls=(0, (3, 2)))); ax.text(53.2, 85.7, "one fall; gaps separate its stones (schematic)", fontsize=6.2, va="center")
ax.plot([3, 177], [80.5, 80.5], color=LIGHT, lw=.5)
ax.text(3, 76.5, "b", fontsize=9, fontweight="bold", va="center"); ax.text(7, 76.5, "Models, all given the same images with the burned-in labels covered", fontsize=7.5, va="center")
box(5, 38, 27, 22, "Thin-section image", "PPL, XPL or RL", fs=6.9)
box(38, 38, 27, 22, "Cover labels", "number, scale bar:\none flat color", ec=GRAY, fc="#f6f6f6"); arrow(32.4, 49, 37.6, 49)
Y = {"DenseNet121": 64, "Swin, whole image": 51.5, "Swin, patches": 39, "VLM": 26.5}
txt = {"DenseNet121": "224 px image; one model per level", "Swin, whole image": "224 px image; group head + type head", "Swin, patches": "up to 32 patches, mean of their scores", "VLM": "Llama 3.2 11B + LoRA; writes a type name"}
for n, y in Y.items():
    box(76, y, 49, 10, n, txt[n], ec=ORANGE if n == "VLM" else BLUE, fc="#fdf4ee" if n == "VLM" else "#f4f7fb"); ax.plot([65.4, 70.5, 70.5], [49, 49, y + 5], color=INK2, lw=.8); arrow(70.5, y + 5, 75.6, y + 5)
box(136, 45, 39, 24, "Answer per image", "5 groups, 32 types", ec=GRAY, fc="#f6f6f6")
for y in (69, 56.5, 44): ax.plot([125.4, 130.5], [y, y], color=INK2, lw=.8)
ax.plot([130.5, 130.5], [31.5, 69], color=INK2, lw=.8); ax.plot([125.4, 130.5], [31.5, 31.5], color=INK2, lw=.8); arrow(130.5, 57, 135.6, 57)
box(136, 26.5, 39, 11, "Answer per meteorite", "all its images together", ec=GRAY, fc="#f6f6f6"); arrow(155.5, 44.6, 155.5, 37.9)
ax.plot([3, 177], [21.5, 21.5], color=LIGHT, lw=.5)
ax.text(3, 17.5, "c", fontsize=9, fontweight="bold", va="center"); ax.text(7, 17.5, "Rule for combining Swin and the VLM, chosen on the validation images", fontsize=7.5, va="center")
box(5, 3, 34, 10.5, "VLM type", "for this image", ec=ORANGE, fc="#fdf4ee"); box(50, 3, 72, 10.5, "Is it one of the 32 types, and in Swin's group?", "", ec=GRAY, fc="#f6f6f6", fs=6.8); arrow(39.4, 8.2, 49.6, 8.2)
box(136, 9.2, 39, 6.6, "yes: keep the VLM type", "", ec=ORANGE, fc="#fdf4ee", fs=6.6); box(136, .9, 39, 6.6, "no: use the Swin type", "", ec=BLUE, fs=6.6); arrow(122.4, 9.6, 135.6, 12.4); arrow(122.4, 6.8, 135.6, 4.2)
save(fig, "Fig2_framework")
