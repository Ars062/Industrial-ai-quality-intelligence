# PatchCore Reproducibility and Evaluation

Run all commands from the project root using its `.venv`. If dependencies are not installed yet, run `python -m pip install -r requirements.txt` first.

## Baseline backup

```bash
cp -p models/patchcore/patchcore_metal_nut.ckpt models/patchcore/patchcore_metal_nut_baseline.ckpt
cp -a results/patchcore_metal_nut results/patchcore_metal_nut_baseline
```

## Fit

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B src/vision/train_patchcore.py \
  --seed 42 \
  --checkpoint models/patchcore/patchcore_metal_nut_repro.ckpt
```

The fit uses `data/mvtec/metal_nut/train/good` only. The script applies global seeding, deterministic cuDNN settings, and a guard that rejects any fit image outside `train/good` or overlapping the test split.

## Evaluate

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B src/vision/test_patchcore.py \
  --checkpoint models/patchcore/patchcore_metal_nut_repro.ckpt \
  --output-dir results/patchcore_metal_nut_repro
```

Outputs in `results/patchcore_metal_nut_repro/`:

- `metrics.json` — image and pixel AUROC/F1 from Anomalib.
- `predictions.json` — one row per test image with scores, labels, and anomaly-map paths.
- `per_category.json` — counts, score statistics, image AUROC vs normal for each defect category, and pixel AUROC per defect category.
- `checkpoint_verification.json` — reload confirmation, device, memory-bank shape, and parameter count.
- `anomaly_maps/` — anomaly map for every test image.
- `representative/` — one median-score image, anomaly map, and overlay per category.

## Inference

The running application continues to use the preserved working checkpoint at `models/patchcore/patchcore_metal_nut.ckpt`.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -c 'from src.vision.inference_service import get_service; print(get_service().predict_file("data/mvtec/metal_nut/test/bent/000.png"))'
```

Generated inference artifacts are written under `results/inference/`.

## Notes

- Dataset: 220 `train/good`, 115 test images (22 good, 93 defective), 93 defect masks.
- Validation split during fit is `SYNTHETIC`; it is derived from `train/good` and does not use the test split.
- Pixel-level metrics are computed only for categories with ground-truth masks (`bent`, `color`, `flip`, `scratch`).
- `good` has no ground-truth mask directory, so pixel AUROC is not applicable for it.
