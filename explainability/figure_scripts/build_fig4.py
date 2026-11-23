#!/usr/bin/env python3
"""Fig. 4 — real ANSMET thin sections and their stage-1 SHAP attributions.

Inputs
  figure_data/ansmet/*.jpg + provenance.json   real XPL micrographs (NASA, public domain)
  figure_data/shap/<stem>.npz                  from shap_explain.py (trained checkpoint)
  figure_data/shap/curves.npz (optional)       deletion curves over held-out images

If any per-sample .npz is missing the figure is rendered in DEMO mode: the
model-derived layers (attribution, probabilities, curves, shares) are synthetic
stand-ins, every such panel is tagged and the whole figure is watermarked, and
the output file names end in -DEMO. Never submit a DEMO render.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from PIL import Image
from skimage.segmentation import slic

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from shap_explain import annotation_mask, DEFAULT_CLASSES  # noqa: E402

DATA = os.path.join(ROOT, 'figure_data', 'ansmet')
SHAPDIR = os.path.join(ROOT, 'figure_data', 'shap')

plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'Nimbus Sans',
                                         'DejaVu Sans'],
                     'font.size': 6, 'pdf.fonttype': 42,
                     'text.color': '#1a1a1a', 'axes.edgecolor': '#808080',
                     'axes.linewidth': 0.5, 'xtick.color': '#4d4d4d', 'ytick.color': '#4d4d4d',
                     'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
                     'xtick.major.size': 2, 'ytick.major.size': 2,
                     'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5,
                     'axes.spines.top': False, 'axes.spines.right': False})

BLUE, VERM = '#0072B2', '#D55E00'
INK2, INK3, LINE, GRID = '#555555', '#8c8c8c', '#bdbdbd', '#e6e6e6'
GROUP_KEYS = [('achondrite', 'Achondrite'), ('carbonaceous', 'Carbonaceous'),
              ('ordinary', 'Ordinary'), ('enstatite', 'Enstatite'), ('stony', 'Stony-iron'),
              ('iron', 'Iron'), ('other', 'Other chondrite')]
trapz = getattr(np, 'trapezoid', None) or np.trapz


def group_key(name):
    n = str(name).lower()
    return next((k for k, _ in GROUP_KEYS if k in n), n)


def short_name(name):
    n = str(name).lower()
    return next((v for k, v in GROUP_KEYS if k in n), str(name))


def true_index(classes, class1):
    keys = [group_key(c) for c in classes]
    k = group_key(class1)
    return keys.index(k) if k in keys else None
DIV = LinearSegmentedColormap.from_list('div', [BLUE, '#f2f2f2', VERM])

W, H = 183.0, 199.0
fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=300)
fig.patch.set_facecolor('white')


def axmm(x, y_top, w, h):
    return fig.add_axes([x / W, 1 - (y_top + h) / H, w / W, h / H])


def ftext(x, y_top, s, size=6, **kw):
    kw.setdefault('va', 'top')
    return fig.text(x / W, 1 - y_top / H, s, fontsize=size, **kw)


def panel(x, y, letter, title, note=None, demo=False):
    ftext(x, y, letter, size=8, fontweight='bold')
    ftext(x + 3.6, y + 0.5, title, size=6.5)
    yn = y + 3.7
    if note:
        ftext(x + 3.6, yn, note, size=5, color=INK2)
        yn += 2.8
    if demo:
        ftext(x + 3.6, yn, 'DEMO stand-in', size=5, color='#c00000', fontweight='bold')


def outline(t, lw=1.0):
    t.set_path_effects([pe.withStroke(linewidth=lw, foreground=(0, 0, 0, 0.65))])
    return t


# ------------------------------------------------------------------ data
prov = json.load(open(os.path.join(DATA, 'provenance.json')))
samples = []
for p in prov:
    stem = os.path.splitext(p['file'])[0]
    img = np.asarray(Image.open(os.path.join(DATA, p['file'])).convert('RGB'))
    npz = os.path.join(SHAPDIR, f'{stem}.npz')
    samples.append(dict(p=p, stem=stem, img=img, npz=npz if os.path.exists(npz) else None))
DEMO = any(s['npz'] is None for s in samples)
curves_path = os.path.join(SHAPDIR, 'curves.npz')


def demo_result(s, k):
    """Synthetic stand-in shaped like shap_explain.py output. Not model output."""
    img = s['img']
    rng = np.random.default_rng(10 + k)
    segs = slic(img, n_segments=120, compactness=10, start_label=0).astype(np.int32)
    n = segs.max() + 1
    lum = img.mean(axis=2)
    tex = np.array([lum[segs == i].std() for i in range(n)])
    z = (tex - tex.mean()) / (tex.std() + 1e-9)
    classes = list(DEFAULT_CLASSES)
    true_c = true_index(classes, s['p']['class1'])
    phi = np.zeros((n, len(classes)))
    phi[:, true_c] = 0.012 * (z + 0.3 * rng.standard_normal(n))
    probs = rng.dirichlet(np.ones(len(classes)) * 0.6) * 0.2
    probs[true_c] = 0.0
    probs = probs / probs.sum() * (1 - [0.91, 0.84, 0.88][k])
    probs[true_c] = [0.91, 0.84, 0.88][k]
    frac = np.linspace(0, 1, 21)
    p0 = probs[true_c]
    d_shap = p0 * np.exp(-5.5 * frac) + 0.03
    d_rand = np.stack([np.clip(p0 * (1 - frac ** 1.4) + 0.02 * rng.standard_normal(21), 0, 1)
                       for _ in range(5)])
    am = annotation_mask(img)
    amap = np.abs(phi[:, true_c])[segs]
    return dict(segments=segs, phi=phi, probs=probs, pred=true_c, classes=np.array(classes),
                deletion_frac=frac, deletion_shap=d_shap, deletion_random=d_rand,
                annot_share_attr=float(amap[am].sum() / amap.sum()) * 0.35,
                annot_share_area=float(am.mean()))


for k, s in enumerate(samples):
    if s['npz']:
        r = dict(np.load(s['npz']))
        r['pred'] = int(r['pred'])
        s['r'] = r
    else:
        s['r'] = demo_result(s, k)

# ------------------------------------------------------------------ layout
XA, XB, XC, XD = 7.0, 48.5, 90.0, 145.0
S, Z = 38.0, 29.0
ROW0, PITCH = 12.5, 41.5
panel(2.0, 2.0, 'a', 'XPL micrograph', 'curated ANSMET classification')
panel(XB - 4.5, 2.0, 'b', 'SHAP attribution, stage 1', 'on greyscale micrograph', DEMO)
panel(XC - 4.5, 2.0, 'c', 'Highest-attribution region', 'outline: top 10% superpixels', DEMO)
panel(XD - 22.0, 2.0, 'd', 'Stage-1 output', 'blue, predicted; bold, curated group', DEMO)

for k, s in enumerate(samples):
    img, r, p = s['img'], s['r'], s['p']
    h, w = img.shape[:2]
    side = min(w, int(0.80 * h))
    x0 = (w - side) // 2
    crop = img[:side, x0:x0 + side]
    segs = r['segments'][:side, x0:x0 + side]
    pred = r['pred']
    phi_map = r['phi'][:, pred][segs]
    vmax = np.abs(r['phi'][:, pred]).max() + 1e-12
    v = np.clip(phi_map / vmax, -1, 1)
    pxmm = p['px_per_mm_measured_from_burned_in_scale_bar']
    y = ROW0 + k * PITCH

    # zoom window: maximise positive attribution
    zw = int(0.30 * side)
    pos = np.clip(phi_map, 0, None)
    ii = np.pad(pos.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best, zy, zx = -1, 0, 0
    for yy in range(0, side - zw, 6):
        for xx in range(0, side - zw, 6):
            if (xx < 0.5 * side and yy < 0.2 * side) or \
               (xx + zw > 0.55 * side and yy + zw > 0.86 * side):
                continue
            sm = ii[yy + zw, xx + zw] - ii[yy, xx + zw] - ii[yy + zw, xx] + ii[yy, xx]
            if sm > best:
                best, zy, zx = sm, yy, xx

    # a: micrograph
    ax = axmm(XA, y, S, S)
    ax.imshow(crop, interpolation='lanczos')
    ax.set_axis_off()
    outline(ax.text(0.035, 0.965, p['sample_number'], transform=ax.transAxes, color='white',
                    fontsize=6, fontweight='bold', va='top'))
    outline(ax.text(0.035, 0.885, p['classification'], transform=ax.transAxes, color='white',
                    fontsize=5.5, va='top'))
    bar_px = pxmm
    ax.plot([side * 0.95 - bar_px, side * 0.95], [side * 0.94] * 2, color='white', lw=1.4,
            solid_capstyle='butt')
    outline(ax.text(side * 0.95 - bar_px / 2, side * 0.915, '1 mm', color='white', fontsize=5.5,
                    ha='center', va='bottom'), lw=1.2)
    for a_ in (ax,):
        a_.add_patch(Rectangle((zx, zy), zw, zw, fill=False, ec='white', lw=0.6))

    # b: attribution overlay on grayscale reference
    ax = axmm(XB, y, S, S)
    lum = crop.astype(float) @ np.array([0.299, 0.587, 0.114]) / 255.0
    base = np.repeat((0.10 + 0.80 * lum)[..., None], 3, -1)
    rgba = DIV((v + 1) / 2)
    alpha = (np.abs(v) ** 0.75 * 0.9)[..., None]
    comp = base * (1 - alpha) + rgba[..., :3] * alpha
    ax.imshow(comp, interpolation='nearest')
    ax.set_axis_off()
    ax.add_patch(Rectangle((zx, zy), zw, zw, fill=False, ec='white', lw=0.6))
    outline(ax.text(0.035, 0.965, f'→ {short_name(r["classes"][pred])}', transform=ax.transAxes,
                    color='white', fontsize=5.5, va='top'))

    # c: zoom, top-attribution superpixels outlined
    ax = axmm(XC, y + (S - Z) / 2, Z, Z)
    ax.imshow(crop[zy:zy + zw, zx:zx + zw], interpolation='lanczos', extent=(0, zw, zw, 0))
    thr = np.quantile(r['phi'][:, pred], 0.90)
    top = (phi_map[zy:zy + zw, zx:zx + zw] >= thr).astype(float)
    if top.any() and not top.all():
        cs = ax.contour(np.arange(zw) + 0.5, np.arange(zw) + 0.5, top, levels=[0.5],
                        colors='white', linewidths=0.7)
        cs.set_path_effects([pe.withStroke(linewidth=1.5, foreground='black')])
    ax.set_xlim(0, zw); ax.set_ylim(zw, 0); ax.set_axis_off()
    ax.add_patch(Rectangle((0, 0), zw, zw, fill=False, ec='#4d4d4d', lw=0.5))
    zb = 0.25 * pxmm
    ax.plot([zw * 0.94 - zb, zw * 0.94], [zw * 0.93] * 2, color='white', lw=1.2, solid_capstyle='butt')
    outline(ax.text(zw * 0.94 - zb / 2, zw * 0.90, '250 µm', color='white', fontsize=5,
                    ha='center', va='bottom'), lw=1.2)

    # d: stage-1 probabilities
    ax = axmm(XD, y + 4.0, 31.0, S - 8.0)
    classes = [str(c) for c in r['classes']]
    t_idx = true_index(classes, p['class1'])
    yy = np.arange(len(classes))[::-1]
    for ci, (yi, pr) in enumerate(zip(yy, r['probs'])):
        ax.barh(yi, pr, height=0.62, color=BLUE if ci == pred else LINE, edgecolor='none')
    ax.text(r['probs'][pred] + 0.03, yy[pred], f'{r["probs"][pred]:.2f}', va='center', fontsize=5)
    ax.set_yticks(yy)
    ax.set_yticklabels([short_name(c) for c in classes])
    for ci, lab in enumerate(ax.get_yticklabels()):
        if ci == t_idx:
            lab.set_fontweight('bold')
    ax.tick_params(axis='y', length=0, pad=2)
    ax.spines['left'].set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    if k == len(samples) - 1:
        ax.set_xticklabels(['0', '0.5', '1'])
        ax.set_xlabel('Probability', fontsize=6, labelpad=1.5)
    else:
        ax.set_xticklabels([])

# colour bar under b
cy = ROW0 + 2 * PITCH + S + 2.5
cax = axmm(XB + 6, cy + 3.0, S - 12, 1.8)
cax.imshow(np.linspace(-1, 1, 256)[None, :], aspect='auto', cmap=DIV, extent=(-1, 1, 0, 1))
cax.set_yticks([]); cax.set_xticks([-1, 0, 1]); cax.set_xticklabels(['−1', '0', '1'])
cax.tick_params(length=1.5, pad=1)
for sp in cax.spines.values():
    sp.set_visible(False)
ftext(XB + S / 2, cy + 8.6, 'SHAP value, normalized to max |φ|', size=5.5, ha='center', color=INK2)
ftext(XB + 6, cy + 0.2, 'against', size=5, ha='left', color=INK2)
ftext(XB + S - 6, cy + 0.2, 'for predicted group', size=5, ha='right', color=INK2)

# ------------------------------------------------------------------ e: deletion curves
ye = cy + 15.0
panel(2.0, ye, 'e', 'Deletion test', 'superpixels replaced by blurred image', DEMO)
ax = axmm(14.0, ye + 10.5, 62.0, 25.0)
if os.path.exists(curves_path) and not DEMO:
    c = np.load(curves_path)
    frac, shp, rnd = c['frac'], c['shap'], c['random']
    n_curve = len(shp)
else:
    frac = samples[0]['r']['deletion_frac']
    shp = np.stack([s['r']['deletion_shap'] for s in samples])
    rnd = np.stack([s['r']['deletion_random'].mean(0) for s in samples])
    n_curve = len(samples)


def band(a):
    m = a.mean(0)
    if len(a) < 3:
        return m, m, m
    se = a.std(0, ddof=1) / np.sqrt(len(a))
    return m, m - 1.96 * se, m + 1.96 * se


x = frac * 100
m_r, m_s = band(rnd)[0], band(shp)[0]
below = np.where(m_s < 0.45 * m_s[0])[0]
if (m_r - m_s).max() > 0.08 and len(below):
    j_r, j_s = int(np.argmax(m_r - m_s)), int(below[0])
    pos_r, pos_s = (2, 0.05, 'bottom'), (3, 0.04, 'bottom')
else:
    j_r, j_s = int(len(x) * 0.55), int(len(x) * 0.08)
    pos_r, pos_s = (0, 0.06, 'bottom'), (0, -0.06, 'top')
for arr, col, lab, ls, j, (dx, dy, va) in [
        (rnd, INK3, 'random order', (0, (3, 1.5)), j_r, pos_r),
        (shp, VERM, 'SHAP order', '-', j_s, pos_s)]:
    m, lo, hi = band(arr)
    ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
    ax.plot(x, m, color=col, lw=1.2, ls=ls)
    auc = trapz(m, frac)
    ax.text(x[j] + dx, m[j] + dy, f'{lab}, AUC {auc:.2f}', fontsize=5.2, va=va,
            color='#1a1a1a')
ax.set_xlim(0, 100); ax.set_ylim(0, 1)
ax.set_xticks([0, 25, 50, 75, 100]); ax.set_yticks([0, 0.5, 1])
ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.set_xlabel('Superpixels removed (%)', fontsize=6, labelpad=1.5)
ax.set_ylabel('p(predicted group)', fontsize=6, labelpad=1.5)
ftext(14.0 + 62.0, ye + 4.2, f'mean ± 95% CI, n = {n_curve} images', size=5, color=INK2, ha='right')

# ------------------------------------------------------------------ f: shortcut check
panel(104.0, ye, 'f', 'Attribution on burned-in labels', None, DEMO)
ax = axmm(128.0, ye + 11.0, 44.0, 21.0)
names = [s['p']['sample_number'] for s in samples]
yy = np.arange(len(samples))[::-1]
for yi, s in zip(yy, samples):
    a_, ar = s['r']['annot_share_attr'] * 100, s['r']['annot_share_area'] * 100
    ax.plot([a_, ar], [yi, yi], color=LINE, lw=1.0, zorder=1)
    ax.scatter([ar], [yi], s=16, facecolor='white', edgecolor=INK3, lw=0.9, zorder=2)
    ax.scatter([a_], [yi], s=16, color=VERM, lw=0, zorder=3)
ax.set_yticks(yy); ax.set_yticklabels(names)
ax.tick_params(axis='y', length=0, pad=2)
ax.spines['left'].set_visible(False)
xm = max(12, np.ceil(max(max(s['r']['annot_share_attr'], s['r']['annot_share_area'])
                         for s in samples) * 100 / 4 + 0.5) * 4)
ax.set_xlim(0, xm); ax.set_ylim(-0.6, len(samples) - 0.4)
ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.set_xlabel('Share (%)', fontsize=6, labelpad=1.5)
lg = axmm(128.0, ye + 6.8, 44.0, 2.5); lg.set_axis_off(); lg.set_xlim(0, 1); lg.set_ylim(0, 1)
lg.scatter([0.02], [0.5], s=14, color=VERM, lw=0)
lg.text(0.06, 0.5, '|SHAP| on labels', va='center', fontsize=5.2)
lg.scatter([0.50], [0.5], s=14, facecolor='white', edgecolor=INK3, lw=0.9)
lg.text(0.54, 0.5, 'image area of labels', va='center', fontsize=5.2)

if DEMO:
    fig.text(0.5, 0.5, 'DEMO — NOT MODEL OUTPUT', fontsize=34, color='#c00000', alpha=0.22,
             ha='center', va='center', rotation=32, fontweight='bold', zorder=100)
    ftext(W - 2, H - 3.5, 'DEMO: attribution, probabilities and curves are synthetic stand-ins; '
          'run shap_explain.py with the trained checkpoint', size=5, ha='right', color='#c00000')

suffix = '-DEMO' if DEMO else ''
fig.savefig(os.path.join(ROOT, f'Fig-4-shap{suffix}.pdf'))
fig.savefig(os.path.join(ROOT, f'Fig-4-shap{suffix}.png'), dpi=600)
fig.savefig(os.path.join(HERE, '_preview_fig4.png'), dpi=170)
print('saved', 'DEMO' if DEMO else 'REAL')
