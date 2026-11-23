from __future__ import annotations

from dataclasses import dataclass
import warnings


def _torch():
    import torch

    return torch


def _nn():
    import torch.nn as nn

    return nn


@dataclass(frozen=True)
class ModelSpec:
    model_name: str
    pretrained: bool = True
    use_dual_head: bool = True


def build_backbone(model_name: str, pretrained: bool = True):
    nn = _nn()
    try:
        import timm  # type: ignore

        try:
            backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0, global_pool="avg")
        except Exception:
            if pretrained:
                warnings.warn("Falling back to randomly initialized timm Swin weights.")
                backbone = timm.create_model(model_name, pretrained=False, num_classes=0, global_pool="avg")
            else:
                raise
        feature_dim = int(getattr(backbone, "num_features"))
        return backbone, feature_dim, "timm"
    except Exception:
        pass

    try:
        from torchvision import models as tvm  # type: ignore

        name = model_name.lower()
        weights = None
        if pretrained:
            if "swin_small" in name:
                weights = tvm.Swin_S_Weights.DEFAULT
            elif "swin_base" in name:
                weights = tvm.Swin_B_Weights.DEFAULT
            else:
                weights = tvm.Swin_T_Weights.DEFAULT
        if "swin_small" in name:
            backbone = tvm.swin_s(weights=weights)
        elif "swin_base" in name:
            backbone = tvm.swin_b(weights=weights)
        else:
            backbone = tvm.swin_t(weights=weights)
        if pretrained and weights is None:
            warnings.warn("Falling back to randomly initialized torchvision Swin weights.")
        feature_dim = int(backbone.head.in_features)
        backbone.head = nn.Identity()
        return backbone, feature_dim, "torchvision"
    except Exception as exc:  # pragma: no cover - dependency error path
        raise RuntimeError(
            "Unable to build a Swin backbone. Install timm or torchvision with Swin support."
        ) from exc


class PatchSwinClassifier:
    def __init__(self, backbone, feature_dim: int, num_fine_classes: int, num_coarse_classes: int | None = None, dropout: float = 0.2):
        nn = _nn()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.fine_head = nn.Linear(feature_dim, num_fine_classes)
        self.coarse_head = nn.Linear(feature_dim, num_coarse_classes) if num_coarse_classes else None

    def parameters(self):
        return self.backbone.parameters()  # type: ignore[attr-defined]

    def train(self, mode: bool = True):
        self.backbone.train(mode)
        self.dropout.train(mode)
        self.fine_head.train(mode)
        if self.coarse_head is not None:
            self.coarse_head.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def to(self, device):
        self.backbone.to(device)
        self.dropout.to(device)
        self.fine_head.to(device)
        if self.coarse_head is not None:
            self.coarse_head.to(device)
        return self

    def state_dict(self):
        state = {"backbone": self.backbone.state_dict(), "fine_head": self.fine_head.state_dict()}
        if self.coarse_head is not None:
            state["coarse_head"] = self.coarse_head.state_dict()
        return state

    def load_state_dict(self, state):
        self.backbone.load_state_dict(state["backbone"])
        self.fine_head.load_state_dict(state["fine_head"])
        if self.coarse_head is not None and "coarse_head" in state:
            self.coarse_head.load_state_dict(state["coarse_head"])

    def __call__(self, x):
        torch = _torch()
        features = self.backbone(x)
        if isinstance(features, (tuple, list)):
            features = features[0]
        if features.ndim > 2:
            features = torch.flatten(features, 1)
        features = self.dropout(features)
        output = {"fine_logits": self.fine_head(features)}
        if self.coarse_head is not None:
            output["coarse_logits"] = self.coarse_head(features)
        return output


def build_model(model_name: str, num_fine_classes: int, num_coarse_classes: int | None = None, pretrained: bool = True):
    backbone, feature_dim, source = build_backbone(model_name, pretrained=pretrained)
    model = PatchSwinClassifier(backbone, feature_dim, num_fine_classes, num_coarse_classes=num_coarse_classes)
    return model, source
