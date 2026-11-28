from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from anomalib.data.utils import ValSplitMode
from anomalib.models import Patchcore
from PIL import Image

from src.vision.patchcore_service import (
    CATEGORY,
    DATASET_ROOT,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    PROJECT_ROOT,
    RESULTS_ROOT,
    build_checkpoint_callback,
    build_datamodule,
    build_engine,
    build_model,
    resolve_checkpoint_path,
    set_deterministic,
)


DEFAULT_OUTPUT_DIR = RESULTS_ROOT / "patchcore_metal_nut_evaluation"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test the fitted PatchCore checkpoint on metal_nut.")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--val-split-mode",
        choices=[mode.value for mode in ValSplitMode],
        default=ValSplitMode.SYNTHETIC.value,
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, nargs=2, default=DEFAULT_IMAGE_SIZE, metavar=("H", "W"))
    parser.add_argument("--accelerator", default="gpu")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def resolve_output_dir(value: str | Path | None) -> Path:
    if value is None:
        return DEFAULT_OUTPUT_DIR
    candidate = Path(value).expanduser()
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def image_paths(batch) -> list[str]:
    value = getattr(batch, "image_path", None) or []
    if isinstance(value, (str, Path)):
        return [str(value)]
    return [str(item) for item in value]


def batch_size(batch) -> int:
    image = getattr(batch, "image", None)
    if isinstance(image, torch.Tensor) and image.ndim > 0:
        return int(image.shape[0])
    return len(image_paths(batch))


def at(value, index):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return value
        return value[index] if index < value.shape[0] else None
    if isinstance(value, (list, tuple, np.ndarray)):
        return value[index] if index < len(value) else None
    return value


def scalar(value, index):
    item = at(value, index)
    if item is None:
        return None
    if isinstance(item, torch.Tensor):
        return float(item.detach().cpu().reshape(-1)[0].item()) if item.numel() else None
    if isinstance(item, np.ndarray):
        return float(item.reshape(-1)[0]) if item.size else None
    if hasattr(item, "item"):
        try:
            return item.item()
        except Exception:
            pass
    return item if isinstance(item, (int, float, str, bool)) or item is None else str(item)


def map_to_float_array(value):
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
    return array.astype(np.float32)


def anomaly_map_to_uint8(value):
    array = map_to_float_array(value)
    if array is None:
        return None
    low = float(np.min(array))
    high = float(np.max(array))
    if high > low:
        array = (array - low) / (high - low)
    else:
        array = np.zeros_like(array)
    return np.clip(array * 255.0, 0, 255).astype(np.uint8)


def roc_auc(labels, scores):
    labels = np.asarray(labels, dtype=np.uint8)
    scores = np.asarray(scores, dtype=np.float64)
    positives = labels == 1
    negative_count = int((labels == 0).sum())
    positive_count = int(positives.sum())
    if positive_count == 0 or negative_count == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0 + 1.0
        start = end
    positive_rank_sum = float(ranks[positives].sum())
    return (positive_rank_sum - positive_count * (positive_count + 1) / 2.0) / (positive_count * negative_count)


def category_from_path(value):
    if not value:
        return "unknown"
    path = Path(value)
    return path.parent.name or "unknown"


def mask_path_for(image_path):
    if not image_path:
        return None
    path = Path(image_path)
    category = category_from_path(image_path)
    if category in ("good", "unknown"):
        return None
    return DATASET_ROOT / CATEGORY / "ground_truth" / category / f"{path.stem}_mask.png"


def add_pixel_sample(accumulator, image_path, raw_map):
    mask_path = mask_path_for(image_path)
    if mask_path is None or not mask_path.exists():
        return
    scores = map_to_float_array(raw_map)
    if scores is None:
        return
    with Image.open(mask_path) as mask_image:
        resized = mask_image.convert("L").resize((scores.shape[1], scores.shape[0]), Image.Resampling.NEAREST)
        labels = (np.asarray(resized, dtype=np.uint8) > 0).astype(np.uint8)
    category = category_from_path(image_path)
    accumulator[category]["scores"].append(scores.reshape(-1))
    accumulator[category]["labels"].append(labels.reshape(-1))


def summarize_categories(rows, pixel_auc):
    grouped = defaultdict(list)
    for row in rows:
        grouped[category_from_path(row.get("image_path"))].append(row)
    good_scores = [
        float(row["pred_score"])
        for row in rows
        if category_from_path(row.get("image_path")) == "good" and row.get("pred_score") is not None
    ]
    summary = {}
    for category, group in sorted(grouped.items()):
        scores = [float(row["pred_score"]) for row in group if row.get("pred_score") is not None]
        labels = [int(float(row["gt_label"])) for row in group if row.get("gt_label") is not None]
        entry = {
            "count": len(group),
            "gt_label_counts": {str(value): labels.count(value) for value in sorted(set(labels))},
            "pred_label_counts": {
                str(value): sum(1 for row in group if row.get("pred_label") == value)
                for value in sorted({row.get("pred_label") for row in group if row.get("pred_label") is not None})
            },
            "score_mean": float(np.mean(scores)) if scores else None,
            "score_min": float(np.min(scores)) if scores else None,
            "score_max": float(np.max(scores)) if scores else None,
        }
        if category not in ("good", "unknown"):
            entry["image_auroc_vs_good"] = roc_auc(labels + [0] * len(good_scores), scores + good_scores)
            entry["pixel_auroc"] = pixel_auc.get(category)
        summary[category] = entry
    return summary


def verify_checkpoint(checkpoint: Path, accelerator: str):
    device = "cuda" if accelerator == "gpu" and torch.cuda.is_available() else "cpu"
    model = Patchcore.load_from_checkpoint(str(checkpoint), map_location=device)
    model.eval()
    bank = model.model.memory_bank.detach().cpu()
    result = {
        "checkpoint": str(checkpoint),
        "device": device,
        "memory_bank_shape": list(bank.shape),
        "parameter_count": sum(int(parameter.numel()) for parameter in model.parameters()),
    }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def save_representative_maps(rows, output_dir: Path):
    grouped = defaultdict(list)
    for row in rows:
        map_path = row.get("anomaly_map")
        if map_path and Path(map_path).exists() and row.get("pred_score") is not None and row.get("image_path"):
            grouped[category_from_path(row.get("image_path"))].append(row)
    representative_root = output_dir / "representative"
    manifest = {}
    for category, group in sorted(grouped.items()):
        scores = sorted(float(row["pred_score"]) for row in group)
        median_score = scores[len(scores) // 2]
        selected = min(
            group,
            key=lambda row: (abs(float(row["pred_score"]) - median_score), Path(row["image_path"]).name),
        )
        image_path = Path(selected["image_path"])
        map_path = Path(selected["anomaly_map"])
        destination = representative_root / category
        destination.mkdir(parents=True, exist_ok=True)
        saved_image = destination / image_path.name
        saved_map = destination / map_path.name
        shutil.copy2(image_path, saved_image)
        shutil.copy2(map_path, saved_map)
        with Image.open(image_path) as image_source:
            base = image_source.convert("RGB")
        with Image.open(map_path) as map_source:
            heat = map_source.convert("L")
        base = base.resize(heat.size, Image.Resampling.BILINEAR)
        mask = heat.point(lambda value: min(value * 2, 255))
        overlay = Image.composite(Image.new("RGB", heat.size, (255, 0, 0)), base, mask)
        saved_overlay = destination / f"{image_path.stem}_overlay.png"
        overlay.save(saved_overlay)
        manifest[category] = {
            "image_path": str(image_path),
            "pred_score": float(selected["pred_score"]),
            "pred_label": selected.get("pred_label"),
            "anomaly_map": str(map_path),
            "saved_files": [str(saved_image), str(saved_map), str(saved_overlay)],
        }
    (representative_root / "representative.json").write_text(
        json.dumps(jsonable(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def image_key(batch, index: int, fallback_index: int) -> str:
    paths = image_paths(batch)
    if index < len(paths):
        path = Path(paths[index])
        return f"{path.parent.name or 'image'}_{path.stem}"
    return f"sample_{fallback_index:04d}"


def flatten_predictions(predictions):
    for item in predictions or []:
        if isinstance(item, (list, tuple)):
            yield from item
        else:
            yield item


def main() -> None:
    args = parse_args()
    set_deterministic(args.seed)
    checkpoint = resolve_checkpoint_path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    checkpoint_info = verify_checkpoint(checkpoint, args.accelerator)

    datamodule = build_datamodule(
        val_split_mode=args.val_split_mode,
        seed=args.seed,
        num_workers=args.num_workers,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
    )
    model = build_model(image_size=tuple(args.image_size))
    engine = build_engine(
        callbacks=[build_checkpoint_callback()],
        accelerator=args.accelerator,
        devices=args.devices,
    )

    metrics = engine.test(model=model, datamodule=datamodule, ckpt_path=str(checkpoint))
    predictions = engine.predict(
        model=model,
        datamodule=datamodule,
        return_predictions=True,
        ckpt_path=str(checkpoint),
    )

    output_dir = resolve_output_dir(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    maps_dir = output_dir / "anomaly_maps"
    maps_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(jsonable(metrics), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    rows = []
    map_count = 0
    sample_index = 0
    pixel_accumulator = defaultdict(lambda: {"scores": [], "labels": []})
    for batch in flatten_predictions(predictions):
        paths = image_paths(batch)
        for index in range(batch_size(batch)):
            image_path = paths[index] if index < len(paths) else None
            raw_map = at(getattr(batch, "anomaly_map", None), index)
            row = {
                "image_path": image_path,
                "pred_score": scalar(getattr(batch, "pred_score", None), index),
                "pred_label": scalar(getattr(batch, "pred_label", None), index),
                "gt_label": scalar(getattr(batch, "gt_label", None), index),
            }
            add_pixel_sample(pixel_accumulator, image_path, raw_map)
            map_array = anomaly_map_to_uint8(raw_map)
            if map_array is not None:
                map_path = maps_dir / f"{image_key(batch, index, sample_index)}.png"
                Image.fromarray(map_array).save(map_path)
                row["anomaly_map"] = str(map_path)
                map_count += 1
            rows.append(row)
            sample_index += 1

    pixel_auc = {}
    for category, values in sorted(pixel_accumulator.items()):
        scores = np.concatenate(values["scores"])
        labels = np.concatenate(values["labels"])
        pixel_auc[category] = roc_auc(labels, scores)

    predictions_path = output_dir / "predictions.json"
    predictions_path.write_text(json.dumps(jsonable(rows), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    per_category = summarize_categories(rows, pixel_auc)
    per_category_path = output_dir / "per_category.json"
    per_category_path.write_text(json.dumps(jsonable(per_category), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    checkpoint_path = output_dir / "checkpoint_verification.json"
    checkpoint_path.write_text(json.dumps(jsonable(checkpoint_info), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    representative = save_representative_maps(rows, output_dir)
    report = {
        "checkpoint": str(checkpoint),
        "checkpoint_verification": checkpoint_info,
        "metrics": jsonable(metrics),
        "per_category": jsonable(per_category),
        "representative": jsonable(representative),
    }
    report_path = output_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(jsonable(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Checkpoint verification: {checkpoint_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Predictions: {predictions_path} ({len(rows)} samples, {map_count} anomaly maps)")
    print(f"Per-category: {per_category_path}")
    print(f"Representative maps: {output_dir / 'representative' / 'representative.json'}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
