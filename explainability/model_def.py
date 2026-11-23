"""Adapter for the Patch-Swin (Swin-Tiny, dual-head) checkpoint in WebApp/Data/best_model.pth.

The checkpoint is a flat state dict (backbone / shared_proj / fine_head / coarse_head) trained
on 224 px patches. This file:
  * rebuilds that architecture (same module names, so the weights load directly),
  * exposes only the 5 coarse logits to SHAP,
  * mirrors the web app's inference: several 224 px patches cut from the full-resolution image
    at an even grid, logits mean-pooled ("Mean" strategy).

FIG4_GRID controls the patch grid (default 3 -> 9 patches covering the image; 2 -> 4 patches,
about 2x faster but leaves the image centre unseen on larger images).
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_NAME = 'swin_tiny_patch4_window7_224'
N_FINE = 32
PATCH = 224
GRID = int(os.environ.get('FIG4_GRID', '3'))
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class PatchSwinCoarse(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        import timm
        self.backbone = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0, global_pool='avg')
        dim = self.backbone.num_features
        self.shared_proj = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.2))
        self.fine_head = nn.Linear(dim, N_FINE)
        self.coarse_head = nn.Linear(dim, n_classes)

    def forward(self, x):  # (B, P, 3, 224, 224) -> (B, n_classes) mean-pooled coarse logits
        b, p = x.shape[:2]
        feats = self.shared_proj(self.backbone(x.flatten(0, 1)))
        return self.coarse_head(feats).view(b, p, -1).mean(1)


def build_model(n_classes):
    return PatchSwinCoarse(n_classes)


def preprocess(batch_uint8):
    x = torch.from_numpy(batch_uint8).permute(0, 3, 1, 2).float() / 255.0
    h, w = x.shape[-2:]
    if min(h, w) < PATCH:  # upscale tiny images so a full patch fits
        s = PATCH / min(h, w)
        x = F.interpolate(x, size=(max(PATCH, round(h * s)), max(PATCH, round(w * s))),
                          mode='bilinear', align_corners=False)
        h, w = x.shape[-2:]
    tops = np.linspace(0, h - PATCH, GRID).round().astype(int)
    lefts = np.linspace(0, w - PATCH, GRID).round().astype(int)
    patches = torch.stack([x[..., t:t + PATCH, l:l + PATCH] for t in tops for l in lefts], 1)
    return (patches - MEAN.unsqueeze(1)) / STD.unsqueeze(1)
