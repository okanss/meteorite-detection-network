from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .data import PatchExample
from .model import build_model


def _torch():
    import torch

    return torch


def _nn():
    import torch.nn as nn

    return nn


def build_transforms(train: bool, patch_size: int):
    try:
        from torchvision import transforms as T  # type: ignore
    except Exception as exc:  # pragma: no cover - dependency error path
        raise RuntimeError("torchvision is required for patch transforms.") from exc

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    ops = []
    if train:
        ops.extend([
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(15),
        ])
    ops.extend([T.ToTensor(), T.Normalize(mean=mean, std=std)])
    return T.Compose(ops)


def build_dataset_class():
    try:
        from torch.utils.data import Dataset  # type: ignore
    except Exception as exc:  # pragma: no cover - dependency error path
        raise RuntimeError("PyTorch is required to build the dataset.") from exc

    class AntarcticPatchDataset(Dataset):
        def __init__(self, examples, fine_label_to_idx, coarse_label_to_idx, transform=None, patch_size: int = 224):
            self.examples = examples
            self.fine_label_to_idx = fine_label_to_idx
            self.coarse_label_to_idx = coarse_label_to_idx
            self.transform = transform
            self.patch_size = patch_size

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, idx):
            from PIL import Image

            ex: PatchExample = self.examples[idx]
            with Image.open(ex.image_path) as img:
                patch = img.convert("RGB").crop((ex.left, ex.top, ex.left + ex.width, ex.top + ex.height))
                if patch.size != (self.patch_size, self.patch_size):
                    patch = patch.resize((self.patch_size, self.patch_size))

            if self.transform is not None:
                patch = self.transform(patch)

            return {
                "pixel_values": patch,
                "fine_label": self.fine_label_to_idx[ex.fine_label],
                "coarse_label": self.coarse_label_to_idx[ex.coarse_label],
                "fine_label_name": ex.fine_label,
                "coarse_label_name": ex.coarse_label,
                "sample_id": ex.sample_id,
                "image_file": ex.image_file,
                "patch_index": ex.patch_index,
                "left": ex.left,
                "top": ex.top,
                "width": ex.width,
                "height": ex.height,
            }

    return AntarcticPatchDataset


@dataclass(frozen=True)
class TrainResult:
    model: object
    history: list[dict]
    best_epoch: int
    best_metric: float
    model_source: str


def _make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int):
    from torch.utils.data import DataLoader  # type: ignore

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=False,
        drop_last=False,
    )


def _step_batch(batch, model, optimizer, criterion, device, use_dual_head: bool, coarse_loss_weight: float):
    torch = _torch()
    pixel_values = batch["pixel_values"].to(device)
    fine_targets = batch["fine_label"].to(device)
    coarse_targets = batch["coarse_label"].to(device)

    outputs = model(pixel_values)
    loss = criterion(outputs["fine_logits"], fine_targets)
    if use_dual_head and "coarse_logits" in outputs:
        loss = loss + coarse_loss_weight * criterion(outputs["coarse_logits"], coarse_targets)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu().item())


def _evaluate_patch_accuracy(model, loader, device):
    torch = _torch()
    model.eval()
    total = 0
    correct = 0
    with torch.no_grad():
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device)
            fine_targets = batch["fine_label"].to(device)
            outputs = model(pixel_values)
            preds = outputs["fine_logits"].argmax(dim=1)
            total += int(fine_targets.shape[0])
            correct += int((preds == fine_targets).sum().item())
    return correct / total if total else 0.0


def train_model(
    train_dataset,
    val_dataset,
    num_fine_classes: int,
    num_coarse_classes: int,
    model_name: str,
    pretrained: bool,
    use_dual_head: bool,
    lr: float,
    weight_decay: float,
    epochs: int,
    batch_size: int,
    num_workers: int,
    coarse_loss_weight: float,
    device,
    output_dir: Path,
):
    import torch

    model, model_source = build_model(
        model_name=model_name,
        num_fine_classes=num_fine_classes,
        num_coarse_classes=num_coarse_classes if use_dual_head else None,
        pretrained=pretrained,
    )
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.backbone.parameters() if hasattr(model, "backbone") else [], lr=lr, weight_decay=weight_decay)
    if hasattr(model, "fine_head"):
        optimizer.add_param_group({"params": model.fine_head.parameters()})
    if hasattr(model, "coarse_head") and model.coarse_head is not None:
        optimizer.add_param_group({"params": model.coarse_head.parameters()})

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    criterion = torch.nn.CrossEntropyLoss()

    train_loader = _make_loader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = _make_loader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    best_metric = -1.0
    best_epoch = 0
    history: list[dict] = []
    best_path = output_dir / "best_model.pt"
    last_path = output_dir / "last_model.pt"
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        batches = 0
        for batch in train_loader:
            loss = _step_batch(batch, model, optimizer, criterion, device, use_dual_head, coarse_loss_weight)
            running_loss += loss
            batches += 1

        scheduler.step()
        val_accuracy = _evaluate_patch_accuracy(model, val_loader, device)
        train_loss = running_loss / batches if batches else 0.0
        history.append({"epoch": epoch, "train_loss": train_loss, "val_patch_accuracy": val_accuracy})

        if val_accuracy >= best_metric:
            best_metric = val_accuracy
            best_epoch = epoch
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "metric": val_accuracy}, best_path)

        torch.save({"model_state": model.state_dict(), "epoch": epoch, "metric": val_accuracy}, last_path)

    checkpoint = torch.load(best_path if best_path.exists() else last_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device)

    return TrainResult(model=model, history=history, best_epoch=best_epoch, best_metric=best_metric, model_source=model_source)
