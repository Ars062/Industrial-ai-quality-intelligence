from __future__ import annotations

import logging
import os
import shutil
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from anomalib.data import PredictDataset
from PIL import Image, ImageOps

from src.vision.patchcore_service import (
    DEFAULT_IMAGE_SIZE,
    PROJECT_ROOT,
    RESULTS_ROOT,
    build_model,
    resolve_checkpoint_path,
)

logger = logging.getLogger(__name__)

ALLOWED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
INFERENCE_ROOT = RESULTS_ROOT / "inference"


@dataclass(frozen=True)
class VisionResult:
    image_path: str
    pred_score: float
    pred_label: int
    anomaly_map: str
    overlay: str
    device: str


def _to_uint8_map(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    array = np.squeeze(array)
    while array.ndim > 2 and array.shape[0] == 1:
        array = np.squeeze(array[0])
    if array.ndim == 3 and array.shape[-1] == 1:
        array = np.squeeze(array[..., 0])
    if array.ndim != 2 or array.size == 0:
        return None
    array = array.astype(np.float32)
    low = float(np.min(array))
    high = float(np.max(array))
    if high > low:
        array = (array - low) / (high - low)
    else:
        array = np.zeros_like(array)
    return np.clip(array * 255.0, 0, 255).astype(np.uint8)


def _scalar(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        flat = value.detach().cpu().reshape(-1)
        if flat.numel() == 0:
            raise ValueError("empty scalar tensor")
        return float(flat[0].item())
    if isinstance(value, np.ndarray):
        flat = value.reshape(-1)
        if flat.size == 0:
            raise ValueError("empty scalar array")
        return float(flat[0])
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _predict_once(model: Any, tensor: torch.Tensor) -> Any:
    with torch.no_grad():
        raw_output = model.model(tensor)
    if model.post_processor is None:
        return raw_output
    return model.post_processor(raw_output)


def _unlink(paths: list[Path]) -> None:
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.exception("Failed to remove staged artifact: %s", path)


def _remove_empty_dirs(paths: list[Path]) -> None:
    for path in reversed(paths):
        try:
            path.rmdir()
        except OSError:
            pass


class PatchCoreInferenceService:
    def __init__(
        self,
        checkpoint: str | Path | None = None,
        image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
        accelerator: str = "gpu",
    ) -> None:
        self.checkpoint = resolve_checkpoint_path(checkpoint)
        if not self.checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {_relative(self.checkpoint)}")
        self.image_size = tuple(image_size)
        self.accelerator = accelerator
        self._lock = threading.RLock()
        self._model = None
        self._device: torch.device | None = None

    def _validate_model(self, model: Any) -> None:
        pre_processor = getattr(model, "pre_processor", None)
        transform = getattr(pre_processor, "transform", None)
        if transform is None:
            raise RuntimeError("Loaded checkpoint has no pre-processor transform.")
        torch_model = getattr(model, "model", None)
        memory_bank = getattr(torch_model, "memory_bank", None)
        if memory_bank is None:
            raise RuntimeError("Loaded checkpoint has no PatchCore memory bank.")
        for item in getattr(transform, "transforms", []):
            if type(item).__name__ != "Resize":
                continue
            size = tuple(getattr(item, "size", ()) or ())
            if size and size != self.image_size:
                raise RuntimeError(
                    f"Checkpoint transform size {list(size)} does not match configured image size {list(self.image_size)}."
                )
            break

    def _ensure_loaded(self) -> tuple[Any, torch.device]:
        if self._model is None or self._device is None:
            if not self.checkpoint.exists():
                raise FileNotFoundError(f"Checkpoint not found: {_relative(self.checkpoint)}")
            if self.accelerator == "gpu" and not torch.cuda.is_available():
                raise RuntimeError("CUDA is not available; PatchCore inference requires the GPU runtime.")
            device = torch.device("cuda" if self.accelerator == "gpu" else "cpu")
            try:
                model = build_model(image_size=self.image_size)
                model = model.load_from_checkpoint(str(self.checkpoint), map_location=str(device))
            except FileNotFoundError:
                logger.exception("PatchCore checkpoint disappeared: %s", _relative(self.checkpoint))
                raise
            except Exception as exc:
                logger.exception("Failed to load PatchCore checkpoint: %s", _relative(self.checkpoint))
                raise RuntimeError(f"Failed to load checkpoint '{_relative(self.checkpoint)}'.") from exc
            try:
                self._validate_model(model)
            except RuntimeError as exc:
                logger.exception("PatchCore checkpoint is incompatible: %s", _relative(self.checkpoint))
                raise RuntimeError(f"Checkpoint '{_relative(self.checkpoint)}' is incompatible: {exc}") from exc
            model.eval()
            model.to(device)
            self._model = model
            self._device = device
        return self._model, self._device

    def status(self) -> dict[str, Any]:
        return {
            "checkpoint": _relative(self.checkpoint),
            "checkpoint_exists": self.checkpoint.exists(),
            "image_size": list(self.image_size),
            "accelerator": self.accelerator,
            "cuda_available": torch.cuda.is_available(),
            "loaded": self._model is not None,
            "device": str(self._device) if self._device is not None else None,
        }

    def _validate_source_image(self, source: Path) -> None:
        try:
            with Image.open(source) as image:
                image.verify()
            with Image.open(source) as image:
                width, height = image.size
            if width <= 0 or height <= 0:
                raise ValueError("image has invalid dimensions")
        except Exception as exc:
            logger.warning("Rejected invalid image %s: %s", _relative(source), type(exc).__name__)
            raise ValueError(f"Invalid or unreadable image: '{_relative(source)}'.") from exc

    def predict_file(self, image_path: str | Path, *, output_dir: str | Path | None = None) -> VisionResult:
        source = Path(image_path).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f"Image not found: {source}")
        if source.suffix.lower() not in ALLOWED_IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image extension: {source.suffix or '<none>'}")
        self._validate_source_image(source)

        with self._lock:
            model, device = self._ensure_loaded()
            self._validate_model(model)
            transform = getattr(model.pre_processor, "transform", None)
            try:
                dataset = PredictDataset(path=source, transform=transform)
                item = dataset[0]
            except Exception as exc:
                logger.exception("Failed to prepare image for PatchCore inference: %s", _relative(source))
                raise ValueError(f"Unable to prepare image for inference: '{_relative(source)}'.") from exc

            tensor = getattr(item, "image", None)
            if isinstance(tensor, torch.Tensor) and tensor.ndim == 3:
                tensor = tensor.unsqueeze(0)
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.ndim != 4
                or tensor.shape[0] != 1
                or tensor.shape[1] != 3
                or tensor.shape[2] <= 0
                or tensor.shape[3] <= 0
            ):
                shape = tuple(tensor.shape) if isinstance(tensor, torch.Tensor) else type(tensor).__name__
                logger.error("PatchCore received invalid image tensor shape: %s", shape)
                raise ValueError(f"Invalid image tensor produced for inference: {shape}.")
            tensor = tensor.to(device)
            try:
                output = _predict_once(model, tensor)
                score = _scalar(getattr(output, "pred_score"))
                label = int(_scalar(getattr(output, "pred_label")))
                map_array = _to_uint8_map(getattr(output, "anomaly_map"))
                if map_array is None:
                    raise ValueError("unusable anomaly map")
            except Exception as exc:
                logger.exception("PatchCore returned an invalid prediction for %s", _relative(source))
                raise RuntimeError("PatchCore returned an invalid prediction.") from exc

        root = Path(output_dir).expanduser() if output_dir else INFERENCE_ROOT
        if not root.is_absolute():
            root = PROJECT_ROOT / root
        images_dir = root / "images"
        maps_dir = root / "anomaly_maps"
        overlays_dir = root / "overlays"
        directories = (images_dir, maps_dir, overlays_dir)
        created_dirs: list[Path] = []

        token = uuid.uuid4().hex
        saved_image = images_dir / f"{token}{source.suffix.lower()}"
        map_path = maps_dir / f"{token}.png"
        overlay_path = overlays_dir / f"{token}.png"
        staged_image = saved_image.with_suffix(saved_image.suffix + ".tmp")
        staged_map = map_path.with_name(f"{map_path.stem}.tmp.png")
        staged_overlay = overlay_path.with_name(f"{overlay_path.stem}.tmp.png")
        staged_paths = [staged_image, staged_map, staged_overlay]
        promoted_paths: list[Path] = []

        try:
            if not root.exists():
                root.mkdir(parents=True, exist_ok=True)
                created_dirs.append(root)
            for directory in directories:
                if not directory.exists():
                    directory.mkdir(parents=True, exist_ok=True)
                    created_dirs.append(directory)
            shutil.copyfile(source, staged_image)
            Image.fromarray(map_array).save(staged_map)
            base = Image.open(staged_image).convert("RGB").resize(self.image_size)
            heat = ImageOps.colorize(Image.fromarray(map_array), black="black", white="red").convert("RGB")
            Image.blend(base, heat, 0.45).save(staged_overlay)
            os.replace(staged_image, saved_image)
            promoted_paths.append(saved_image)
            os.replace(staged_map, map_path)
            promoted_paths.append(map_path)
            os.replace(staged_overlay, overlay_path)
            promoted_paths.append(overlay_path)
        except Exception as exc:
            _unlink(promoted_paths + staged_paths)
            _remove_empty_dirs(created_dirs)
            logger.exception("Failed to save PatchCore artifacts for %s", _relative(source))
            raise RuntimeError(f"Failed to save PatchCore artifacts for '{_relative(source)}'.") from exc

        return VisionResult(
            image_path=_relative(saved_image),
            pred_score=score,
            pred_label=label,
            anomaly_map=_relative(map_path),
            overlay=_relative(overlay_path),
            device=str(device),
        )


_SERVICE: PatchCoreInferenceService | None = None
_SERVICE_LOCK = threading.Lock()


def get_service() -> PatchCoreInferenceService:
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = PatchCoreInferenceService()
        return _SERVICE
