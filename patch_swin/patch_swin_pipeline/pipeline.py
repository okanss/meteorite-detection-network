from __future__ import annotations

import json
import random
from pathlib import Path

from .config import build_pipeline_config, ensure_images_available
from .data import (
    build_image_records,
    build_patch_examples,
    make_label_map,
    split_by_sample,
    split_summary,
)
from .evaluation import (
    classification_metrics,
    export_manifest,
    export_metrics,
    export_predictions,
    inference_on_loader,
)
from .train import build_dataset_class, build_transforms, train_model


def _torch():
    import torch

    return torch


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch = _torch()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device():
    torch = _torch()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _prepare_datasets(config):
    images_dir = ensure_images_available(config.images_dir, config.images_zip, config.drive_folder)
    records = build_image_records(config.dataset_json, images_dir)
    train_records, val_records, test_records = split_by_sample(records, seed=config.train.seed)

    fine_label_to_idx, fine_idx_to_label = make_label_map([r.fine_label for r in records])
    coarse_label_to_idx, coarse_idx_to_label = make_label_map([r.coarse_label for r in records])

    train_examples = build_patch_examples(
        train_records,
        patch_size=config.patch.patch_size,
        stride=config.patch.stride,
        max_patches=config.patch.max_patches,
        seed=config.train.seed,
        deterministic=False,
    )
    val_examples = build_patch_examples(
        val_records,
        patch_size=config.patch.patch_size,
        stride=config.patch.stride,
        max_patches=config.patch.max_patches,
        seed=config.train.seed,
        deterministic=True,
    )
    test_examples = build_patch_examples(
        test_records,
        patch_size=config.patch.patch_size,
        stride=config.patch.stride,
        max_patches=config.patch.max_patches,
        seed=config.train.seed,
        deterministic=True,
    )

    DatasetCls = build_dataset_class()
    train_dataset = DatasetCls(
        train_examples,
        fine_label_to_idx,
        coarse_label_to_idx,
        transform=build_transforms(True, config.patch.patch_size),
        patch_size=config.patch.patch_size,
    )
    val_dataset = DatasetCls(
        val_examples,
        fine_label_to_idx,
        coarse_label_to_idx,
        transform=build_transforms(False, config.patch.patch_size),
        patch_size=config.patch.patch_size,
    )
    test_dataset = DatasetCls(
        test_examples,
        fine_label_to_idx,
        coarse_label_to_idx,
        transform=build_transforms(False, config.patch.patch_size),
        patch_size=config.patch.patch_size,
    )

    return {
        "records": records,
        "train_records": train_records,
        "val_records": val_records,
        "test_records": test_records,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "fine_label_to_idx": fine_label_to_idx,
        "fine_idx_to_label": fine_idx_to_label,
        "coarse_label_to_idx": coarse_label_to_idx,
        "coarse_idx_to_label": coarse_idx_to_label,
        "split_summary": split_summary(train_records, val_records, test_records),
    }


def _extract_metrics(split_name: str, eval_result: dict) -> list[dict]:
    rows = [
        {"split": split_name, "level": "patch", "strategy": "patch", **eval_result["patch_metrics"]},
        {"split": split_name, "level": "image", "strategy": "mean", **eval_result["image_metrics_mean"]},
        {"split": split_name, "level": "image", "strategy": "confidence", **eval_result["image_metrics_confidence"]},
    ]
    if eval_result.get("coarse_metrics"):
        rows.append({"split": split_name, "level": "coarse_patch", "strategy": "patch", **eval_result["coarse_metrics"]})
    return rows


def run_pipeline(config=None) -> dict:
    config = config or build_pipeline_config()
    _seed_everything(config.train.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    data = _prepare_datasets(config)
    device = _device()

    train_result = train_model(
        train_dataset=data["train_dataset"],
        val_dataset=data["val_dataset"],
        num_fine_classes=len(data["fine_label_to_idx"]),
        num_coarse_classes=len(data["coarse_label_to_idx"]),
        model_name=config.train.model_name,
        pretrained=config.train.pretrained,
        use_dual_head=config.train.use_dual_head,
        lr=config.train.lr,
        weight_decay=config.train.weight_decay,
        epochs=config.train.epochs,
        batch_size=config.train.batch_size,
        num_workers=config.train.num_workers,
        coarse_loss_weight=config.train.coarse_loss_weight,
        device=device,
        output_dir=config.output_dir,
    )

    torch = _torch()
    from torch.utils.data import DataLoader  # type: ignore

    test_loader = DataLoader(
        data["test_dataset"],
        batch_size=config.train.batch_size,
        shuffle=False,
        num_workers=config.train.num_workers,
        pin_memory=False,
        persistent_workers=False,
        drop_last=False,
    )
    val_loader = DataLoader(
        data["val_dataset"],
        batch_size=config.train.batch_size,
        shuffle=False,
        num_workers=config.train.num_workers,
        pin_memory=False,
        persistent_workers=False,
        drop_last=False,
    )

    val_eval = inference_on_loader(
        train_result.model,
        val_loader,
        device,
        data["fine_idx_to_label"],
        data["coarse_idx_to_label"],
    )
    test_eval = inference_on_loader(
        train_result.model,
        test_loader,
        device,
        data["fine_idx_to_label"],
        data["coarse_idx_to_label"],
    )

    patch_rows = []
    patch_rows.extend({**row, "split": "val"} for row in val_eval["patch_rows"])
    patch_rows.extend({**row, "split": "test"} for row in test_eval["patch_rows"])

    image_rows_mean = []
    image_rows_mean.extend({**row, "split": "val"} for row in val_eval["image_rows_mean"])
    image_rows_mean.extend({**row, "split": "test"} for row in test_eval["image_rows_mean"])

    image_rows_conf = []
    image_rows_conf.extend({**row, "split": "val"} for row in val_eval["image_rows_confidence"])
    image_rows_conf.extend({**row, "split": "test"} for row in test_eval["image_rows_confidence"])

    metrics_rows = []
    metrics_rows.extend(_extract_metrics("val", val_eval))
    metrics_rows.extend(_extract_metrics("test", test_eval))

    export_predictions(
        config.output_dir / "patch_level_predictions.csv",
        patch_rows,
        ["split", "sample_id", "image_file", "patch_index", "left", "top", "width", "height", "true_label", "pred_idx", "pred_label", "confidence"],
    )
    export_predictions(
        config.output_dir / "image_level_predictions.csv",
        image_rows_mean + image_rows_conf,
        ["split", "sample_id", "image_file", "true_label", "pred_idx", "pred_label", "confidence", "num_patches", "strategy"],
    )
    export_metrics(config.output_dir / "evaluation_metrics.csv", metrics_rows)

    manifest = {
        "config": config.to_dict(),
        "dataset": {
            "total_images": len(data["records"]),
            "train_images": len(data["train_records"]),
            "val_images": len(data["val_records"]),
            "test_images": len(data["test_records"]),
            "fine_classes": len(data["fine_label_to_idx"]),
            "coarse_classes": len(data["coarse_label_to_idx"]),
        },
        "training": {
            "best_epoch": train_result.best_epoch,
            "best_metric": train_result.best_metric,
            "history": train_result.history,
            "model_source": train_result.model_source,
        },
        "outputs": {
            "patch_level_predictions_csv": str((config.output_dir / "patch_level_predictions.csv").resolve()),
            "image_level_predictions_csv": str((config.output_dir / "image_level_predictions.csv").resolve()),
            "evaluation_metrics_csv": str((config.output_dir / "evaluation_metrics.csv").resolve()),
            "best_model": str((config.output_dir / "best_model.pt").resolve()),
            "last_model": str((config.output_dir / "last_model.pt").resolve()),
        },
    }
    export_manifest(config.output_dir / "run_manifest.json", manifest)

    return {
        "config": config,
        "manifest": manifest,
        "metrics_rows": metrics_rows,
    }


def main() -> None:
    result = run_pipeline()
    print(json.dumps(result["manifest"]["dataset"], indent=2))
    print(json.dumps(result["manifest"]["training"], indent=2))


if __name__ == "__main__":
    main()
