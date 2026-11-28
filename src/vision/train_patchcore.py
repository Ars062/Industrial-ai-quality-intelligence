from __future__ import annotations

import argparse
from pathlib import Path

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from anomalib.data.utils import ValSplitMode

from src.vision.patchcore_service import (
    CATEGORY,
    DATASET_ROOT,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    build_checkpoint_callback,
    build_datamodule,
    build_engine,
    build_model,
    resolve_checkpoint_path,
    set_deterministic,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit the PatchCore memory bank for metal_nut.")
    parser.add_argument(
        "--val-split-mode",
        choices=[mode.value for mode in ValSplitMode],
        default=ValSplitMode.SYNTHETIC.value,
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, nargs=2, default=DEFAULT_IMAGE_SIZE, metavar=("H", "W"))
    parser.add_argument("--coreset-sampling-ratio", type=float, default=0.1)
    parser.add_argument("--num-neighbors", type=int, default=9)
    parser.add_argument("--accelerator", default="gpu")
    parser.add_argument("--devices", type=int, default=1)
    return parser.parse_args()


def assert_training_data(datamodule) -> None:
    train_frame = datamodule.train_data.samples
    test_frame = datamodule.test_data.samples
    train_paths = {str(Path(path).resolve()) for path in train_frame["image_path"]}
    test_paths = {str(Path(path).resolve()) for path in test_frame["image_path"]}
    expected_root = (DATASET_ROOT / CATEGORY / "train" / "good").resolve()
    unexpected = sorted(path for path in train_paths if not Path(path).is_relative_to(expected_root))
    if unexpected:
        raise RuntimeError(f"Fit data contains images outside train/good: {unexpected[:5]}")
    labels = sorted(str(label) for label in train_frame["label"].unique())
    if labels != ["good"]:
        raise RuntimeError(f"Fit data labels must be only good, found: {labels}")
    overlap = sorted(train_paths & test_paths)
    if overlap:
        raise RuntimeError(f"Fit and test data overlap: {overlap[:5]}")
    print(f"Fit data: {len(train_paths)} images, labels={labels}")
    print(f"Test data: {len(test_paths)} images")


def main() -> None:
    args = parse_args()
    set_deterministic(args.seed)
    datamodule = build_datamodule(
        val_split_mode=args.val_split_mode,
        seed=args.seed,
        num_workers=args.num_workers,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
    )
    datamodule.setup()
    assert_training_data(datamodule)
    model = build_model(
        image_size=tuple(args.image_size),
        coreset_sampling_ratio=args.coreset_sampling_ratio,
        num_neighbors=args.num_neighbors,
    )
    checkpoint = resolve_checkpoint_path(args.checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    engine = build_engine(
        callbacks=[build_checkpoint_callback(dirpath=checkpoint.parent, filename=checkpoint.stem)],
        accelerator=args.accelerator,
        devices=args.devices,
    )

    engine.fit(model=model, datamodule=datamodule)

    saved_path = resolve_checkpoint_path(engine.best_model_path or checkpoint)
    if not saved_path.exists():
        raise FileNotFoundError(f"Expected checkpoint was not created: {saved_path}")
    print(f"Seed: {args.seed}")
    print(f"Checkpoint: {saved_path}")


if __name__ == "__main__":
    main()
