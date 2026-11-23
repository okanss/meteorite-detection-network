from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image

WEBAPP_DIR = Path(__file__).resolve().parent
REPO_PATCH_SWIN = WEBAPP_DIR.parent / "patch_swin"
if str(REPO_PATCH_SWIN) not in sys.path:
    sys.path.insert(0, str(REPO_PATCH_SWIN))

from patch_swin_pipeline.data import load_dataset, make_label_map
from patch_swin_pipeline.model import build_backbone, build_model
from patch_swin_pipeline.train import build_transforms


@dataclass(frozen=True)
class ModelBundle:
    model: Any
    device: torch.device
    fine_idx_to_label: dict[int, str]
    coarse_idx_to_label: dict[int, str] | None
    model_name: str
    patch_size: int
    stride: int
    max_patches: int


def _load_checkpoint(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu")
    return payload if isinstance(payload, dict) else {"model_state": payload}


def _extract_state(payload: dict) -> dict:
    if "model_state" in payload and isinstance(payload["model_state"], dict):
        return payload["model_state"]
    return payload


def _label_maps_from_checkpoint(payload: dict) -> tuple[dict[int, str] | None, dict[int, str] | None]:
    fine2idx = payload.get("fine2idx")
    coarse2idx = payload.get("coarse2idx")
    fine_idx_to_label = {int(v): str(k) for k, v in fine2idx.items()} if isinstance(fine2idx, dict) else None
    coarse_idx_to_label = {int(v): str(k) for k, v in coarse2idx.items()} if isinstance(coarse2idx, dict) else None
    return fine_idx_to_label, coarse_idx_to_label


def _label_maps_from_dataset(dataset_json: Path) -> tuple[dict[int, str], dict[int, str]]:
    payload = load_dataset(dataset_json)

    coarse_values = []
    fine_values = []
    for sample in payload.get("samples", []):
        coarse = str(sample.get("class1name") or "").strip()
        fine = str(sample.get("classification") or "").strip()
        if coarse:
            coarse_values.append(coarse)
        if fine:
            fine_values.append(fine)

    _, fine_idx_to_label = make_label_map(fine_values)
    _, coarse_idx_to_label = make_label_map(coarse_values)
    return fine_idx_to_label, coarse_idx_to_label


def _has_nested_state(state: dict) -> bool:
    return "backbone" in state and isinstance(state.get("backbone"), dict) and "fine_head" in state


class DualHeadSwin(torch.nn.Module):
    def __init__(self, num_fine: int, num_coarse: int | None, model_name: str, drop_rate: float = 0.2):
        super().__init__()
        backbone, feature_dim, _ = build_backbone(model_name, pretrained=False)
        self.backbone = backbone
        self.shared_proj = torch.nn.Sequential(
            torch.nn.LayerNorm(feature_dim),
            torch.nn.Dropout(drop_rate),
        )
        self.fine_head = torch.nn.Linear(feature_dim, num_fine)
        self.coarse_head = torch.nn.Linear(feature_dim, num_coarse) if num_coarse else None

    def forward(self, x):
        features = self.backbone(x)
        if isinstance(features, (tuple, list)):
            features = features[0]
        if features.ndim > 2:
            features = torch.flatten(features, 1)
        features = self.shared_proj(features)
        output = {"fine_logits": self.fine_head(features)}
        if self.coarse_head is not None:
            output["coarse_logits"] = self.coarse_head(features)
        return output


def _build_model_for_state(
    state: dict,
    model_name: str,
    num_fine: int,
    num_coarse: int | None,
    device: torch.device,
) -> Any:
    if _has_nested_state(state):
        model, _ = build_model(
            model_name=model_name,
            num_fine_classes=num_fine,
            num_coarse_classes=num_coarse,
            pretrained=False,
        )
        model.load_state_dict(state)
        return model.to(device)

    model = DualHeadSwin(num_fine=num_fine, num_coarse=num_coarse, model_name=model_name)
    model.load_state_dict(state, strict=False)
    return model.to(device)


def load_model_bundle(
    checkpoint_path: Path,
    model_name: str,
    dataset_json: Path | None,
    patch_size: int,
    stride: int,
    max_patches: int,
) -> ModelBundle:
    payload = _load_checkpoint(checkpoint_path)
    state = _extract_state(payload)

    fine_idx_to_label, coarse_idx_to_label = _label_maps_from_checkpoint(payload)
    if fine_idx_to_label is None or coarse_idx_to_label is None:
        if dataset_json is None:
            raise ValueError("Dataset JSON is required to build label maps when checkpoint metadata is missing.")
        dataset_fine, dataset_coarse = _label_maps_from_dataset(dataset_json)
        fine_idx_to_label = fine_idx_to_label or dataset_fine
        coarse_idx_to_label = coarse_idx_to_label or dataset_coarse

    num_fine = len(fine_idx_to_label)
    num_coarse = len(coarse_idx_to_label) if coarse_idx_to_label else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model_for_state(state, model_name, num_fine, num_coarse, device)
    model.eval()

    return ModelBundle(
        model=model,
        device=device,
        fine_idx_to_label=fine_idx_to_label,
        coarse_idx_to_label=coarse_idx_to_label,
        model_name=model_name,
        patch_size=patch_size,
        stride=stride,
        max_patches=max_patches,
    )


def _sliding_positions(length: int, patch_size: int, stride: int) -> list[int]:
    if length <= patch_size:
        return [0]
    positions = list(range(0, max(length - patch_size, 0) + 1, stride))
    last = max(length - patch_size, 0)
    if positions[-1] != last:
        positions.append(last)
    return sorted(set(positions))


def _enumerate_boxes(width: int, height: int, patch_size: int, stride: int) -> list[tuple[int, int, int, int]]:
    xs = _sliding_positions(width, patch_size, stride)
    ys = _sliding_positions(height, patch_size, stride)
    boxes: list[tuple[int, int, int, int]] = []
    for top in ys:
        for left in xs:
            w = min(patch_size, width - left)
            h = min(patch_size, height - top)
            boxes.append((left, top, w, h))
    return boxes


def _limit_boxes(boxes: list[tuple[int, int, int, int]], max_patches: int) -> list[tuple[int, int, int, int]]:
    if max_patches <= 0 or len(boxes) <= max_patches:
        return boxes
    step = len(boxes) / max_patches
    return [boxes[min(int(round(i * step)), len(boxes) - 1)] for i in range(max_patches)]


def _prepare_patches(
    image: Image.Image,
    patch_size: int,
    stride: int,
    max_patches: int,
) -> tuple[list[Image.Image], list[tuple[int, int, int, int]]]:
    width, height = image.size
    boxes = _enumerate_boxes(width, height, patch_size, stride)
    boxes = _limit_boxes(boxes, max_patches)
    patches: list[Image.Image] = []
    for left, top, w, h in boxes:
        patch = image.crop((left, top, left + w, top + h)).resize((patch_size, patch_size))
        patches.append(patch)
    return patches, boxes


def predict_image(bundle: ModelBundle, image: Image.Image, batch_size: int = 32, top_k_count: int = 5) -> dict[str, Any]:
    transform = build_transforms(False, bundle.patch_size)
    image = image.convert("RGB")
    patches, boxes = _prepare_patches(image, bundle.patch_size, bundle.stride, bundle.max_patches)

    all_fine = []
    all_coarse = []

    with torch.no_grad():
        for idx in range(0, len(patches), batch_size):
            batch = patches[idx : idx + batch_size]
            tensor = torch.stack([transform(patch) for patch in batch]).to(bundle.device)
            outputs = bundle.model(tensor)
            fine_logits = outputs["fine_logits"].detach().cpu()
            all_fine.append(fine_logits)
            if bundle.coarse_idx_to_label is not None and "coarse_logits" in outputs:
                coarse_logits = outputs["coarse_logits"].detach().cpu()
                all_coarse.append(coarse_logits)

    fine_logits = torch.cat(all_fine, dim=0) if all_fine else torch.zeros(0, len(bundle.fine_idx_to_label))
    coarse_logits = torch.cat(all_coarse, dim=0) if all_coarse else None

    def aggregate_mean(logits: torch.Tensor) -> torch.Tensor:
        return logits.mean(dim=0) if logits.numel() else torch.zeros(logits.shape[1])

    def aggregate_confidence(logits: torch.Tensor) -> torch.Tensor:
        if logits.numel() == 0:
            return torch.zeros(logits.shape[1])
        probs = torch.softmax(logits, dim=1)
        weights = probs.max(dim=1).values.unsqueeze(1)
        weighted = (probs * weights).sum(dim=0)
        return weighted / weights.sum().clamp(min=1e-6)

    mean_logits = aggregate_mean(fine_logits)
    conf_logits = aggregate_confidence(fine_logits)
    mean_probs = torch.softmax(mean_logits, dim=0)
    conf_probs = torch.softmax(conf_logits, dim=0)

    def top_k(probs: torch.Tensor, idx_to_label: dict[int, str], k: int) -> list[dict[str, Any]]:
        k = max(1, min(k, probs.numel()))
        values, indices = torch.topk(probs, k=k)
        return [
            {"label": idx_to_label[int(idx)], "score": float(score)}
            for idx, score in zip(indices.tolist(), values.tolist())
        ]

    patch_predictions = []
    if fine_logits.numel() > 0:
        fine_probs_all = torch.softmax(fine_logits, dim=1)
        coarse_probs_all = torch.softmax(coarse_logits, dim=1) if coarse_logits is not None else None
        for idx, (left, top, w, h) in enumerate(boxes):
            fine_probs = fine_probs_all[idx]
            fine_idx = int(fine_probs.argmax().item())
            pred = {
                "left": int(left),
                "top": int(top),
                "width": int(w),
                "height": int(h),
                "fine_label": bundle.fine_idx_to_label[fine_idx],
                "fine_confidence": float(fine_probs.max().item()),
                "fine_probs": [round(float(v), 5) for v in fine_probs.tolist()],
            }
            if coarse_probs_all is not None and bundle.coarse_idx_to_label is not None:
                coarse_probs = coarse_probs_all[idx]
                coarse_idx = int(coarse_probs.argmax().item())
                pred["coarse_label"] = bundle.coarse_idx_to_label[coarse_idx]
                pred["coarse_confidence"] = float(coarse_probs.max().item())
            patch_predictions.append(pred)

    fine_results = {
        "mean": {
            "label": bundle.fine_idx_to_label[int(mean_probs.argmax().item())],
            "confidence": float(mean_probs.max().item()),
            "top_k": top_k(mean_probs, bundle.fine_idx_to_label, top_k_count),
        },
        "confidence": {
            "label": bundle.fine_idx_to_label[int(conf_probs.argmax().item())],
            "confidence": float(conf_probs.max().item()),
            "top_k": top_k(conf_probs, bundle.fine_idx_to_label, top_k_count),
        },
    }

    coarse_results = None
    if coarse_logits is not None and bundle.coarse_idx_to_label is not None:
        coarse_mean = aggregate_mean(coarse_logits)
        coarse_probs = torch.softmax(coarse_mean, dim=0)
        coarse_results = {
            "label": bundle.coarse_idx_to_label[int(coarse_probs.argmax().item())],
            "confidence": float(coarse_probs.max().item()),
            "top_k": top_k(coarse_probs, bundle.coarse_idx_to_label, top_k_count),
        }

    return {
        "num_patches": len(patches),
        "patch_size": bundle.patch_size,
        "stride": bundle.stride,
        "fine": fine_results,
        "coarse": coarse_results,
        "patch_predictions": patch_predictions,
        "fine_labels": [bundle.fine_idx_to_label[i] for i in range(len(bundle.fine_idx_to_label))],
    }
