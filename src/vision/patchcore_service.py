from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
from anomalib.callbacks import ModelCheckpoint
from anomalib.data import MVTecAD
from anomalib.data.utils import ValSplitMode
from anomalib.engine import Engine
from anomalib.models import Patchcore
from lightning import seed_everything
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "data" / "mvtec"
CATEGORY = "metal_nut"
CHECKPOINT_NAME = "patchcore_metal_nut"
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "patchcore" / f"{CHECKPOINT_NAME}.ckpt"
RESULTS_ROOT = PROJECT_ROOT / "results"
DEFAULT_IMAGE_SIZE = (256, 256)
DEFAULT_SEED = 42


def set_deterministic(seed: int = DEFAULT_SEED) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    seed_everything(seed, workers=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_checkpoint_path(checkpoint: str | Path | None = None) -> Path:
    if checkpoint is None:
        return CHECKPOINT_PATH
    candidate = Path(checkpoint).expanduser()
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def build_datamodule(
    val_split_mode: ValSplitMode | str = ValSplitMode.SYNTHETIC,
    seed: int | None = 42,
    num_workers: int = 0,
    train_batch_size: int = 32,
    eval_batch_size: int = 32,
) -> MVTecAD:
    return MVTecAD(
        root=DATASET_ROOT,
        category=CATEGORY,
        train_batch_size=train_batch_size,
        eval_batch_size=eval_batch_size,
        num_workers=num_workers,
        val_split_mode=val_split_mode,
        seed=seed,
    )


def build_model(
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    coreset_sampling_ratio: float = 0.1,
    num_neighbors: int = 9,
    pre_processor: nn.Module | bool | None = None,
) -> Patchcore:
    processor = pre_processor
    if processor is None:
        processor = Patchcore.configure_pre_processor(
            image_size=image_size,
            center_crop_size=None,
        )
    return Patchcore(
        pre_processor=processor,
        coreset_sampling_ratio=coreset_sampling_ratio,
        num_neighbors=num_neighbors,
    )


def build_checkpoint_callback(
    dirpath: str | Path | None = None,
    filename: str = CHECKPOINT_NAME,
) -> ModelCheckpoint:
    return ModelCheckpoint(
        dirpath=str(dirpath or CHECKPOINT_PATH.parent),
        filename=filename,
        auto_insert_metric_name=False,
        enable_version_counter=False,
        save_weights_only=False,
    )


def build_engine(
    callbacks: list | None = None,
    default_root_dir: str | Path = RESULTS_ROOT,
    accelerator: str = "gpu",
    devices: int = 1,
    deterministic: bool = True,
) -> Engine:
    selected_callbacks = callbacks if callbacks is not None else [build_checkpoint_callback()]
    return Engine(
        callbacks=selected_callbacks,
        default_root_dir=default_root_dir,
        accelerator=accelerator,
        devices=devices,
        deterministic=deterministic,
    )
