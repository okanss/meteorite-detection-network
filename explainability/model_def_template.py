"""Optional model description for shap_explain.py (pass with --model-def model_def.py).

You only need this if the sanity check fails to load the checkpoint, or if the
training code used a different architecture or input transform than the default
(Swin-B over 2x2 tiles, mean-pooled, linear head; shorter edge -> 256 px,
four 128 px tiles each resized to 224 px, ImageNet normalisation).

Copy this file to model_def.py and paste in, from the training notebook:

1. The model class(es). If the checkpoint was saved with torch.save(model), the
   class must exist here under the same name so it can be unpickled.

2. build_model(n_classes) -> nn.Module
   Used when the checkpoint is a state_dict. Must build the exact training
   architecture (weights are loaded afterwards; do not load pretrained weights).

3. preprocess(batch_uint8) -> torch.Tensor
   batch_uint8 is a numpy array (B, H, W, 3), dtype uint8, RGB, full-size image.
   Return exactly what model.forward() expects, using the evaluation transform
   (no random augmentation).

Anything you leave out falls back to the default.
"""
import numpy as np  # noqa: F401
import torch  # noqa: F401
import torch.nn as nn  # noqa: F401
import torch.nn.functional as F  # noqa: F401


# class MeteoriteSwin(nn.Module):          # <- paste the training class here
#     def __init__(self, num_classes=7):
#         ...
#     def forward(self, x):
#         ...


# def build_model(n_classes):
#     return MeteoriteSwin(num_classes=n_classes)


# def preprocess(batch_uint8):
#     x = torch.from_numpy(batch_uint8).permute(0, 3, 1, 2).float() / 255.0
#     ...                                    # mirror the training/eval transform
#     return x
