from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


def _torch():
    import torch

    return torch


def softmax(logits: list[float]) -> list[float]:
    if not logits:
        return []
    peak = max(logits)
    exps = [math.exp(v - peak) for v in logits]
    total = sum(exps)
    if total == 0:
        return [1.0 / len(logits) for _ in logits]
    return [v / total for v in exps]


def argmax(values: list[float]) -> int:
    best_idx = 0
    best_value = values[0]
    for idx, value in enumerate(values[1:], start=1):
        if value > best_value:
            best_idx = idx
            best_value = value
    return best_idx


def classification_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    labels = sorted(set(y_true) | set(y_pred))
    if not y_true:
        return {"accuracy": 0.0, "macro_precision": 0.0, "macro_recall": 0.0, "macro_f1": 0.0}

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    per_label = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label.append((precision, recall, f1))

    return {
        "accuracy": correct / len(y_true),
        "macro_precision": sum(v[0] for v in per_label) / len(per_label) if per_label else 0.0,
        "macro_recall": sum(v[1] for v in per_label) / len(per_label) if per_label else 0.0,
        "macro_f1": sum(v[2] for v in per_label) / len(per_label) if per_label else 0.0,
    }


def _image_key(row: dict) -> tuple[str, str]:
    return str(row["sample_id"]), str(row["image_file"])


def aggregate_patch_predictions(rows: list[dict], strategy: str, num_classes: int, idx_to_label: dict[int, str]) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[_image_key(row)].append(row)

    image_rows: list[dict] = []
    for (sample_id, image_file), patches in grouped.items():
        true_label = patches[0]["true_label"]
        if strategy == "confidence":
            weighted = [0.0 for _ in range(num_classes)]
            total_weight = 0.0
            for patch in patches:
                logits = patch["logits"]
                probs = softmax(logits)
                confidence = max(probs) if probs else 0.0
                total_weight += confidence
                for idx, value in enumerate(logits):
                    weighted[idx] += confidence * float(value)
            if total_weight > 0:
                weighted = [value / total_weight for value in weighted]
            pred_idx = argmax(weighted)
            confidence = max(softmax(weighted)) if weighted else 0.0
        else:
            summed = [0.0 for _ in range(num_classes)]
            for patch in patches:
                for idx, value in enumerate(patch["logits"]):
                    summed[idx] += float(value)
            mean_logits = [value / len(patches) for value in summed]
            pred_idx = argmax(mean_logits)
            confidence = max(softmax(mean_logits)) if mean_logits else 0.0

        image_rows.append(
            {
                "sample_id": sample_id,
                "image_file": image_file,
                "true_label": true_label,
                "pred_idx": pred_idx,
                "pred_label": idx_to_label[pred_idx],
                "confidence": confidence,
                "num_patches": len(patches),
                "strategy": strategy,
            }
        )
    return image_rows


def inference_on_loader(model, loader, device, fine_idx_to_label: dict[int, str], coarse_idx_to_label: dict[int, str] | None = None):
    torch = _torch()
    model.eval()

    patch_rows: list[dict] = []
    with torch.no_grad():
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device)
            outputs = model(pixel_values)
            fine_logits = outputs["fine_logits"].detach().cpu().tolist()
            coarse_logits = outputs.get("coarse_logits")
            coarse_logits_list = coarse_logits.detach().cpu().tolist() if coarse_logits is not None else None

            batch_size = len(batch["image_file"])
            for i in range(batch_size):
                logits = [float(v) for v in fine_logits[i]]
                probs = softmax(logits)
                pred_idx = argmax(probs)
                patch_row = {
                    "sample_id": batch["sample_id"][i],
                    "image_file": batch["image_file"][i],
                    "patch_index": int(batch["patch_index"][i]),
                    "left": int(batch["left"][i]),
                    "top": int(batch["top"][i]),
                    "width": int(batch["width"][i]),
                    "height": int(batch["height"][i]),
                    "true_label": batch["fine_label_name"][i],
                    "pred_idx": pred_idx,
                    "pred_label": fine_idx_to_label[pred_idx],
                    "confidence": max(probs) if probs else 0.0,
                    "logits": logits,
                }
                if coarse_logits_list is not None and coarse_idx_to_label is not None:
                    coarse_logits = [float(v) for v in coarse_logits_list[i]]
                    coarse_probs = softmax(coarse_logits)
                    coarse_pred_idx = argmax(coarse_probs)
                    patch_row["coarse_true_label"] = batch["coarse_label_name"][i]
                    patch_row["coarse_pred_idx"] = coarse_pred_idx
                    patch_row["coarse_pred_label"] = coarse_idx_to_label[coarse_pred_idx]
                    patch_row["coarse_confidence"] = max(coarse_probs) if coarse_probs else 0.0
                patch_rows.append(patch_row)

    image_rows_mean = aggregate_patch_predictions(patch_rows, strategy="mean", num_classes=len(fine_idx_to_label), idx_to_label=fine_idx_to_label)
    image_rows_conf = aggregate_patch_predictions(patch_rows, strategy="confidence", num_classes=len(fine_idx_to_label), idx_to_label=fine_idx_to_label)

    patch_true = [row["true_label"] for row in patch_rows]
    patch_pred = [row["pred_label"] for row in patch_rows]
    patch_metrics = classification_metrics(patch_true, patch_pred)

    image_true = [row["true_label"] for row in image_rows_mean]
    image_pred_mean = [row["pred_label"] for row in image_rows_mean]
    image_pred_conf = [row["pred_label"] for row in image_rows_conf]
    image_metrics_mean = classification_metrics(image_true, image_pred_mean)
    image_metrics_conf = classification_metrics(image_true, image_pred_conf)

    coarse_metrics = None
    if coarse_idx_to_label is not None and patch_rows and "coarse_true_label" in patch_rows[0]:
        coarse_true = [row["coarse_true_label"] for row in patch_rows]
        coarse_pred = [row.get("coarse_pred_label", row["coarse_true_label"]) for row in patch_rows]
        coarse_metrics = classification_metrics(coarse_true, coarse_pred)

    return {
        "patch_rows": patch_rows,
        "image_rows_mean": image_rows_mean,
        "image_rows_confidence": image_rows_conf,
        "patch_metrics": patch_metrics,
        "image_metrics_mean": image_metrics_mean,
        "image_metrics_confidence": image_metrics_conf,
        "coarse_metrics": coarse_metrics,
    }


def export_predictions(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            clean = {key: row.get(key, "") for key in fieldnames}
            writer.writerow(clean)


def export_metrics(path: Path, metrics_rows: list[dict]) -> None:
    fieldnames = ["split", "level", "strategy", "accuracy", "macro_precision", "macro_recall", "macro_f1"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in metrics_rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def export_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
