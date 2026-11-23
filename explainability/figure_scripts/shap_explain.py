#!/usr/bin/env python3
"""KernelSHAP explanations for the stage-1 patch-based Swin-B classifier.

Follows the manuscript's Methods ("SHAP explainability"): KernelSHAP with a
superpixel segmentation of the input as the interpretable representation.
Masked superpixels are replaced by a Gaussian-blurred copy of the image.

For each image it writes <out>/<image stem>.npz with:
  segments (H, W) int32       superpixel labels
  phi      (n_seg, C) float   SHAP values per superpixel and class (probability units)
  probs    (C,)               stage-1 softmax output for the unmasked image
  pred     int                predicted class index
  classes  (C,) str
  deletion_frac (S,), deletion_shap (S,), deletion_random (R, S)
                              predicted-class probability while superpixels are
                              removed in SHAP order vs random order
  annot_share_attr, annot_share_area
                              share of |SHAP| and of image area that falls on
                              burned-in labels / scale bars (shortcut check)

With --curve-dir it also writes <out>/curves.npz with deletion curves over a
set of held-out images (figure panel e).

Examples
  python figure_scripts/shap_explain.py --checkpoint stage1_swinb.pt \
      --images figure_data/ansmet/ALH81261_xn.jpg figure_data/ansmet/ALH84191_xn.jpg \
               figure_data/ansmet/ALH84206_xn.jpg --out figure_data/shap
  python figure_scripts/shap_explain.py --checkpoint stage1_swinb.pt --check \
      --images figure_data/ansmet/*.jpg
  python figure_scripts/shap_explain.py --checkpoint stage1_swinb.pt \
      --curve-dir /data/ansmet/test_xn --curve-limit 100 --out figure_data/shap
"""
import argparse
import glob
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.segmentation import slic

DEFAULT_CLASSES = ['Achondrites', 'Carbonaceous chondrites', 'Ordinary chondrites',
                   'Enstatite chondrites', 'Irons', 'Stony-irons', 'Other chondrites']
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class DefaultPatchSwin(nn.Module):
    """Shared Swin-B over 2x2 tiles, mean-pooled features, linear head (manuscript Methods)."""

    def __init__(self, n_classes, backbone):
        super().__init__()
        import timm
        self.backbone = timm.create_model(backbone, pretrained=False, num_classes=0)
        self.head = nn.Linear(self.backbone.num_features, n_classes)

    def forward(self, tiles):  # (B, 4, 3, 224, 224)
        b, t = tiles.shape[:2]
        feats = self.backbone(tiles.flatten(0, 1)).view(b, t, -1).mean(1)
        return self.head(feats)


def load_model_def(path):
    """Import the user's model-definition file.

    Classes it defines are also exposed on __main__, because a model saved with
    torch.save(model) from a notebook pickles its class as __main__.<Name>.
    Optional hooks: build_model(n_classes) -> nn.Module, preprocess(batch_uint8) -> tensor.
    """
    import importlib.util
    import sys
    import __main__
    spec = importlib.util.spec_from_file_location('model_def', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['model_def'] = mod
    spec.loader.exec_module(mod)
    for k, v in vars(mod).items():
        if isinstance(v, type) and not k.startswith('_'):
            setattr(__main__, k, v)
    return mod


def _state_dict(obj):
    for key in ('state_dict', 'model_state_dict', 'model_state', 'model', 'net', 'weights'):
        if isinstance(obj, dict) and isinstance(obj.get(key), dict):
            return obj[key]
    return obj


def load_model(path, n_classes, backbone, device, mod=None):
    try:
        return torch.jit.load(path, map_location=device).eval()
    except Exception:
        pass
    try:
        obj = torch.load(path, map_location=device, weights_only=False)
    except (AttributeError, ModuleNotFoundError) as e:
        raise SystemExit(
            f'The checkpoint is a saved model object whose class is not available ({e}). '
            'Paste that class from the training notebook into model_def.py '
            '(see model_def_template.py) and pass --model-def model_def.py.')
    if isinstance(obj, nn.Module):
        return obj.to(device).eval()
    if isinstance(obj, dict):
        for key in ('model', 'net', 'module'):
            if isinstance(obj.get(key), nn.Module):
                return obj[key].to(device).eval()
    sd = _state_dict(obj)
    if not isinstance(sd, dict):
        raise SystemExit(f'Unrecognised checkpoint content: {type(obj)}')
    model = mod.build_model(n_classes) if mod is not None and hasattr(mod, 'build_model') \
        else DefaultPatchSwin(n_classes, backbone)
    expected = set(model.state_dict())
    best = None
    for prefixes in ((), ('module.',), ('_orig_mod.',), ('module.', '_orig_mod.'), ('model.',),
                     ('module.', 'model.')):
        cand = {}
        for k, v in sd.items():
            for pre in prefixes:
                k = k.removeprefix(pre)
            cand[k] = v
        missing = expected - set(cand)
        if best is None or len(missing) < len(best[1]):
            best = (cand, missing)
    cand, missing = best
    if missing:
        raise SystemExit(
            f'Checkpoint weights do not fit the model ({len(missing)} missing keys, e.g. '
            f'{sorted(missing)[:4]}). Pass --model-def with a build_model(n_classes) that '
            'reproduces the training architecture (see model_def_template.py).')
    model.load_state_dict(cand, strict=False)
    return model.to(device).eval()


def preprocess(batch_uint8, mode):
    """(B, H, W, 3) uint8 -> model input. Must mirror the training transform."""
    x = torch.from_numpy(batch_uint8).permute(0, 3, 1, 2).float() / 255.0
    h, w = x.shape[-2:]
    s = 256 / min(h, w)
    x = F.interpolate(x, size=(round(h * s), round(w * s)), mode='bilinear',
                      antialias=True, align_corners=False)
    h, w = x.shape[-2:]
    top, left = (h - 256) // 2, (w - 256) // 2
    x = x[..., top:top + 256, left:left + 256]
    if mode == 'single':
        x = F.interpolate(x, size=(224, 224), mode='bilinear', antialias=True, align_corners=False)
        return ((x - MEAN) / STD)
    tiles = [x[..., i:i + 128, j:j + 128] for i in (0, 128) for j in (0, 128)]
    tiles = [F.interpolate(t, size=(224, 224), mode='bilinear', align_corners=False) for t in tiles]
    tiles = torch.stack(tiles, 1)  # (B, 4, 3, 224, 224)
    return (tiles - MEAN.unsqueeze(1)) / STD.unsqueeze(1)


def make_predict(model, prep, device, batch):
    @torch.no_grad()
    def predict(imgs):
        out = []
        for i in range(0, len(imgs), batch):
            x = prep(np.array(imgs[i:i + batch])).to(device)
            out.append(torch.softmax(model(x).float(), -1).cpu().numpy())
        return np.concatenate(out)
    return predict


def annotation_boxes(img):
    """Rectangles around the sample label and scale bar burned into ANSMET images.

    The scale bar is the longest near-white horizontal run in the bottom-right
    quarter; the sample label shares its text line in the bottom-left half.
    Returns [(y0, y1, x0, x1), ...] (empty if no bar is found).
    """
    h, w = img.shape[:2]
    a = img.astype(int)
    white = (a.min(axis=2) > 225) & (np.ptp(a, axis=2) < 45)
    best, bar = 0, None
    for y in range(int(h * 0.75), h):
        row = white[y, w // 2:]
        if row.mean() > 0.6:
            continue
        run = mx = end = 0
        for x, v in enumerate(row):
            run = run + 1 if v else 0
            if run > mx:
                mx, end = run, x
        if mx > best:
            best, bar = mx, (y, w // 2 + end - mx + 1, w // 2 + end)
    if bar is None or best < 0.05 * w:
        return []
    by, bx0, bx1 = bar
    pad = int(0.012 * w)
    y0, y1 = max(0, by - int(0.085 * h)), min(h, by + int(0.03 * h))
    boxes = [(y0, y1, max(0, bx0 - pad), min(w, bx1 + pad))]
    cols = white[y0:y1, : w // 2].sum(axis=0) >= 3
    if cols.any():
        xs = np.where(cols)[0]
        x_end, gap = xs[0], 0
        for x in range(xs[0], w // 2):
            gap = 0 if cols[x] else gap + 1
            if cols[x]:
                x_end = x
            if gap > 0.06 * w:
                break
        boxes.append((y0, y1, max(0, xs[0] - pad), min(w, x_end + pad)))
    return boxes


def annotation_mask(img):
    m = np.zeros(img.shape[:2], bool)
    for y0, y1, x0, x1 in annotation_boxes(img):
        m[y0:y1, x0:x1] = True
    return m


def explain_image(path, predict, args):
    import shap
    img = np.asarray(Image.open(path).convert('RGB'))
    blurred = np.stack([gaussian_filter(img[..., c].astype(float), args.blur_sigma)
                        for c in range(3)], -1).astype(np.uint8)
    segs = slic(img, n_segments=args.n_segments, compactness=args.compactness,
                start_label=0).astype(np.int32)
    n_seg = int(segs.max()) + 1

    def compose(keep):  # keep: (b, n_seg) in {0, 1}
        k = keep.astype(bool)[:, segs][..., None]
        return np.where(k, img[None], blurred[None])

    def f(z):
        return np.concatenate([predict(compose(z[i:i + args.batch]))
                               for i in range(0, len(z), args.batch)])

    probs = f(np.ones((1, n_seg)))[0]
    pred = int(probs.argmax())
    explainer = shap.KernelExplainer(f, np.zeros((1, n_seg)))
    sv = explainer.shap_values(np.ones((1, n_seg)), nsamples=args.nsamples, silent=True)
    sv = np.asarray(sv)
    if sv.ndim == 3 and sv.shape[0] == len(probs) and sv.shape[1] == 1:
        phi = sv[:, 0, :].T
    elif sv.ndim == 3:
        phi = sv[0]
    else:
        raise SystemExit(f'Unexpected SHAP output shape {sv.shape}')

    frac = np.linspace(0, 1, args.steps + 1)

    def deletion(order):
        frames = []
        for fr in frac:
            keep = np.ones(n_seg)
            keep[order[:int(round(fr * n_seg))]] = 0
            frames.append(keep)
        return f(np.stack(frames))[:, pred]

    rng = np.random.default_rng(args.seed)
    del_shap = deletion(np.argsort(-phi[:, pred]))
    del_rand = np.stack([deletion(rng.permutation(n_seg)) for _ in range(args.random_orders)])

    am = annotation_mask(img)
    attr_map = np.abs(phi[:, pred])[segs]
    share_attr = float(attr_map[am].sum() / max(attr_map.sum(), 1e-12))
    share_area = float(am.mean())
    return dict(image=os.path.abspath(path), segments=segs, phi=phi.astype(np.float32),
                probs=probs.astype(np.float32), pred=pred, deletion_frac=frac,
                deletion_shap=del_shap, deletion_random=del_rand,
                annot_share_attr=share_attr, annot_share_area=share_area,
                n_segments=n_seg, nsamples=args.nsamples, input_mode=args.input_mode)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--images', nargs='*', default=[])
    ap.add_argument('--curve-dir')
    ap.add_argument('--curve-limit', type=int, default=100)
    ap.add_argument('--out', default='figure_data/shap')
    ap.add_argument('--classes', default=','.join(DEFAULT_CLASSES),
                    help='comma-separated stage-1 class names in training label order')
    ap.add_argument('--model-def', help='Python file with the training model class; optional '
                    'build_model(n_classes) and preprocess(batch_uint8) hooks')
    ap.add_argument('--check', action='store_true',
                    help='only load the model and print top-3 predictions for --images')
    ap.add_argument('--backbone', default='swin_base_patch4_window7_224.ms_in22k')
    ap.add_argument('--input-mode', choices=['tile2x2', 'single'], default='tile2x2')
    ap.add_argument('--n-segments', type=int, default=120)
    ap.add_argument('--compactness', type=float, default=10.0)
    ap.add_argument('--blur-sigma', type=float, default=12.0)
    ap.add_argument('--nsamples', type=int, default=1000)
    ap.add_argument('--curve-nsamples', type=int, default=400)
    ap.add_argument('--steps', type=int, default=20)
    ap.add_argument('--random-orders', type=int, default=5)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else
                    'mps' if torch.backends.mps.is_available() else 'cpu')
    args = ap.parse_args()

    classes = [c.strip() for c in args.classes.split(',')]
    mod = load_model_def(args.model_def) if args.model_def else None
    model = load_model(args.checkpoint, len(classes), args.backbone, args.device, mod)
    if mod is not None and hasattr(mod, 'preprocess'):
        prep = mod.preprocess
    else:
        prep = lambda b: preprocess(b, args.input_mode)  # noqa: E731
    predict = make_predict(model, prep, args.device, args.batch)

    if args.check:
        for p in args.images:
            img = np.asarray(Image.open(p).convert('RGB'))
            pr = predict(img[None])[0]
            if len(pr) != len(classes):
                raise SystemExit(f'Model outputs {len(pr)} classes but --classes lists {len(classes)}')
            top = np.argsort(-pr)[:3]
            print(f'{os.path.basename(p)}: ' + ', '.join(f'{classes[i]} {pr[i]:.3f}' for i in top))
        return

    os.makedirs(args.out, exist_ok=True)

    for p in args.images:
        r = explain_image(p, predict, args)
        r['classes'] = np.array(classes)
        stem = os.path.splitext(os.path.basename(p))[0]
        np.savez_compressed(os.path.join(args.out, f'{stem}.npz'), **r)
        print(f'{stem}: pred={classes[r["pred"]]} p={r["probs"].max():.3f} '
              f'annot share |SHAP|={r["annot_share_attr"]:.3f} (area {r["annot_share_area"]:.3f})')

    if args.curve_dir:
        files = sorted(f for ext in ('jpg', 'jpeg', 'JPG', 'png', 'tif')
                       for f in glob.glob(os.path.join(args.curve_dir, f'*.{ext}')))[:args.curve_limit]
        args.nsamples = args.curve_nsamples
        # Resumable: each finished image is kept in curves_partial.npz, so an interrupted run
        # (e.g. a Colab disconnect) continues where it stopped when started again.
        partial = os.path.join(args.out, 'curves_partial.npz')
        done = {}
        if os.path.exists(partial):
            z = np.load(partial)
            done = {str(f): (s_, r_, h_) for f, s_, r_, h_ in zip(z['files'], z['shap'], z['random'], z['shares'])}
            print(f'resuming: {len([f for f in files if os.path.basename(f) in done])} of {len(files)} already done')
        frac = np.linspace(0, 1, args.steps + 1)
        t0, n_new = time.time(), 0
        for i, p in enumerate(files):
            name = os.path.basename(p)
            if name not in done:
                r = explain_image(p, predict, args)
                done[name] = (r['deletion_shap'], r['deletion_random'].mean(0),
                              np.array([r['annot_share_attr'], r['annot_share_area']]))
                n_new += 1
                kept = [os.path.basename(f) for f in files if os.path.basename(f) in done]
                np.savez_compressed(partial, files=np.array(kept),
                                    shap=np.array([done[k][0] for k in kept]),
                                    random=np.array([done[k][1] for k in kept]),
                                    shares=np.array([done[k][2] for k in kept]))
                el = time.time() - t0
                eta = el / n_new * (len(files) - i - 1)
                print(f'[{i + 1}/{len(files)}] {100 * (i + 1) / len(files):.0f}%  elapsed {el / 60:.1f} min  '
                      f'ETA {eta / 60:.0f} min  {name}', flush=True)
        names = [os.path.basename(f) for f in files]
        np.savez_compressed(os.path.join(args.out, 'curves.npz'), frac=frac,
                            shap=np.array([done[k][0] for k in names]),
                            random=np.array([done[k][1] for k in names]),
                            shares=np.array([done[k][2] for k in names]),
                            files=np.array(names))
        print(f'curves.npz: {len(files)} images')


if __name__ == '__main__':
    main()
