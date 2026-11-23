from __future__ import annotations

import os
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_JSON = REPO_ROOT / "data" / "antarctic_ts_dataset.json.gz"
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "outputs"


def _env_path(name: str, default: Path | None = None) -> Path | None:
    raw = os.environ.get(name, "").strip()
    if raw:
        return Path(raw).expanduser()
    return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def is_colab() -> bool:
    try:
        import google.colab  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def maybe_mount_drive(drive_folder: Path | None) -> bool:
    if not is_colab():
        return False
    try:
        from google.colab import drive  # type: ignore

        drive.mount("/content/drive", force_remount=False)
        return True
    except Exception:
        return False


def ensure_images_available(images_dir: Path, images_zip: Path | None = None, drive_folder: Path | None = None) -> Path:
    if images_dir.exists() and any(images_dir.iterdir()):
        return images_dir

    if drive_folder is not None and is_colab():
        maybe_mount_drive(drive_folder)

    if images_dir.exists() and any(images_dir.iterdir()):
        return images_dir

    if images_zip is not None and images_zip.exists():
        images_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(images_zip, "r") as zf:
            zf.extractall(images_dir)
        return images_dir

    raise FileNotFoundError(
        "No Antarctic images found. Set HMP_IMAGES_DIR to the extracted image folder or HMP_IMAGES_ZIP to a zip archive."
    )


@dataclass(frozen=True)
class PatchConfig:
    patch_size: int = 224
    stride: int = 112
    max_patches: int = 256
    train_sampling: str = "random"
    eval_sampling: str = "full"


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 5
    batch_size: int = 8
    lr: float = 1e-4
    weight_decay: float = 1e-2
    num_workers: int = 0
    seed: int = 42
    coarse_loss_weight: float = 0.5
    model_name: str = "swin_tiny_patch4_window7_224"
    pretrained: bool = True
    use_dual_head: bool = True


@dataclass(frozen=True)
class PipelineConfig:
    dataset_json: Path
    images_dir: Path
    images_zip: Path | None
    drive_folder: Path | None
    output_dir: Path
    patch: PatchConfig
    train: TrainConfig
    timestamp: str

    def to_dict(self) -> dict:
        return {
            "dataset_json": str(self.dataset_json),
            "images_dir": str(self.images_dir),
            "images_zip": str(self.images_zip) if self.images_zip else None,
            "drive_folder": str(self.drive_folder) if self.drive_folder else None,
            "output_dir": str(self.output_dir),
            "patch": asdict(self.patch),
            "train": asdict(self.train),
            "timestamp": self.timestamp,
        }


def build_pipeline_config() -> PipelineConfig:
    dataset_json = _env_path("HMP_DATASET_JSON", DEFAULT_DATASET_JSON)
    if dataset_json is None:
        raise FileNotFoundError("HMP_DATASET_JSON is required or data/antarctic_ts_dataset.json.gz must exist.")

    images_dir = _env_path("HMP_IMAGES_DIR", Path("/content/images"))
    if images_dir is None:
        raise FileNotFoundError("Unable to resolve HMP_IMAGES_DIR.")

    images_zip = _env_path("HMP_IMAGES_ZIP")
    drive_folder = _env_path("HMP_DRIVE_FOLDER")

    patch = PatchConfig(
        patch_size=_env_int("HMP_PATCH_SIZE", 224),
        stride=_env_int("HMP_PATCH_STRIDE", 112),
        max_patches=_env_int("HMP_MAX_PATCHES", 256),
        train_sampling=os.environ.get("HMP_TRAIN_PATCH_SAMPLING", "random").strip().lower() or "random",
        eval_sampling=os.environ.get("HMP_EVAL_PATCH_SAMPLING", "full").strip().lower() or "full",
    )
    train = TrainConfig(
        epochs=_env_int("HMP_EPOCHS", 5),
        batch_size=_env_int("HMP_BATCH_SIZE", 8),
        lr=_env_float("HMP_LR", 1e-4),
        weight_decay=_env_float("HMP_WEIGHT_DECAY", 1e-2),
        num_workers=_env_int("HMP_NUM_WORKERS", 0),
        seed=_env_int("HMP_SEED", 42),
        coarse_loss_weight=_env_float("HMP_COARSE_LOSS_WEIGHT", 0.5),
        model_name=os.environ.get("HMP_MODEL_NAME", "swin_tiny_patch4_window7_224").strip(),
        pretrained=os.environ.get("HMP_PRETRAINED", "1").strip() not in {"0", "false", "False"},
        use_dual_head=os.environ.get("HMP_USE_DUAL_HEAD", "1").strip() not in {"0", "false", "False"},
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_UTC")
    output_root = _env_path("HMP_OUTPUT_DIR", DEFAULT_OUTPUT_ROOT) or DEFAULT_OUTPUT_ROOT
    output_dir = output_root / timestamp

    return PipelineConfig(
        dataset_json=dataset_json,
        images_dir=images_dir,
        images_zip=images_zip,
        drive_folder=drive_folder,
        output_dir=output_dir,
        patch=patch,
        train=train,
        timestamp=timestamp,
    )
