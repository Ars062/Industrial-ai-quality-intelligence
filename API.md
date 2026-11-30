# API Reference

Base URL: `http://127.0.0.1:8000`

## `GET /health`

```json
{
  "status": "ok",
  "vision": {
    "checkpoint": "models/patchcore/patchcore_metal_nut.ckpt",
    "cuda_available": true,
    "device": "cuda",
    "image_size": [256, 256]
  },
  "llm_provider": "groq",
  "database": "results/industrial_ai.db"
}
```

## `POST /vision/predict`

Multipart form field: `file`.

Accepted extensions: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`, `.tif`, `.tiff`. Maximum size: 20 MB.

```bash
curl -F "file=@data/mvtec/metal_nut/test/bent/000.png" \
  http://127.0.0.1:8000/vision/predict
```

```json
{
  "id": 16,
  "image_path": "results/uploads/images/<uuid>.png",
  "pred_score": 0.877231,
  "pred_label": 1,
  "pred_label_text": "Defective",
  "anomaly_map": "results/inference/<uuid>/anomaly_map.png",
  "overlay": "results/inference/<uuid>/overlay.png",
  "device": "cuda"
}
```

| Status | Meaning |
| --- | --- |
| `200` | Prediction stored and returned |
| `400` | Empty upload, unsupported extension, or invalid image |
| `413` | Upload exceeds 20 MB |
| `422` | Missing `file` field |
| `500` | Checkpoint file missing |
| `503` | Vision service unavailable or checkpoint load failed |

## `POST /rfq/parse`

Multipart form fields: `file` (PDF only) and optional `force_new` (`true` creates a new RFQ row even if the RFQ number was already stored). Maximum size: 20 MB. Requires `GROQ_API_KEY` or `ANTHROPIC_API_KEY` in the API process environment. The dashboard sends `force_new=true` so the same PDF can be uploaded repeatedly.

```bash
curl -F "file=@tests/fixtures/rfq_sample.pdf" \
  http://127.0.0.1:8000/rfq/parse

curl -F "force_new=true" -F "file=@tests/fixtures/rfq_sample.pdf" \
  http://127.0.0.1:8000/rfq/parse
```

```json
{
  "id": 16,
  "data": {
    "rfq_number": "RFQ-2049",
    "buyer": "Acme Manufacturing",
    "supplier": "Precision Components Ltd",
    "part_number": "MN-6-SS",
    "part_name": "M6 Stainless Steel Nut",
    "description": null,
    "quantity": 500,
    "unit": null,
    "unit_price": null,
    "currency": "USD",
    "lead_time_days": null,
    "delivery_date": null,
    "incoterm": "FOB",
    "quality_requirements": [],
    "notes": null
  }
}
```

| Status | Meaning |
| --- | --- |
| `200` | Extraction stored and returned |
| `400` | Empty/non-PDF upload or PDF has no extractable text |
| `409` | RFQ number already exists |
| `413` | Upload exceeds 20 MB |
| `422` | Missing file or provider response failed schema validation |
| `502` | Provider/API failure or unexpected parser error |
| `503` | Provider API key missing |
| `504` | Provider request timed out |

## `GET /inspections`

Query parameter: `limit` (1–500, default 50).

Returns newest inspections first, including DB id, timestamps, artifact paths, and device.

## `GET /rfqs`

Query parameter: `limit` (1–500, default 50).

Returns newest RFQs first. Each row includes extracted columns plus a parsed `data` object; the internal canonical `payload` column is omitted.

## `POST /cad/analyze`

Multipart form field: `file` (`.step` or `.stp` only). Maximum size: 25 MB.

Optional form fields: `nominal_x_mm`, `nominal_y_mm`, `nominal_z_mm`, `tolerance_x_mm`, `tolerance_y_mm`, `tolerance_z_mm`. Positive nominal values enable validation for that axis; tolerances default to `0` for supplied nominal axes.

```bash
curl -F "file=@tests/fixtures/sample_box.step" \
  -F "nominal_x_mm=10" -F "tolerance_x_mm=0.5" \
  http://127.0.0.1:8000/cad/analyze
```

```json
{
  "id": 1,
  "source_file": "results/uploads/cad/<uuid>.step",
  "result": {
    "source_file": "results/uploads/cad/<uuid>.step",
    "measured_geometry": {
      "format": "step",
      "bbox_dimensions_mm": {"x_mm": 10.0, "y_mm": 20.0, "z_mm": 30.0},
      "volume_mm3": 6000.0,
      "surface_area_mm2": 2200.0,
      "counts": {"solids": 1, "faces": 6, "edges": 24},
      "geometry_valid": true
    },
    "user_specification": {
      "nominal_dimensions_mm": {"x": 10.0},
      "tolerances_mm": {"x": 0.5}
    },
    "dimensional_validation": {
      "status": "pass",
      "checks": {
        "x": {
          "measured_source": "cad_geometry",
          "nominal_source": "user_input",
          "measured_mm": 10.0,
          "nominal_mm": 10.0,
          "tolerance_mm": 0.5,
          "deviation_mm": 0.0,
          "within_tolerance": true,
          "status": "pass"
        }
      },
      "failed_dimensions": [],
      "measured_source": "cad_geometry",
      "specification_source": "user_input"
    },
    "limitations": [
      "STEP geometry alone cannot detect physical manufacturing defects.",
      "No physical scan processing or CAD-to-scan comparison is included in this phase."
    ]
  }
}
```

`measured_geometry` is calculated from the uploaded STEP file. `user_specification` is caller-supplied and is never inferred from the CAD file.

| Status | Meaning |
| --- | --- |
| `200` | Geometry analyzed and stored |
| `400` | Empty/non-STEP upload, invalid STEP geometry, no solid geometry, or invalid nominal/tolerance value |
| `413` | Upload exceeds 25 MB |
| `422` | Missing `file` field |
| `503` | CAD parser unavailable |

## `GET /cad/analyses`

Query parameter: `limit` (1–500, default 50).

Returns newest CAD analyses first. Each row includes scalar measurements plus a parsed `data` object with the full result.

## Error format

FastAPI errors use the standard shape:

```json
{"detail": "human-readable message"}
```

Provider errors are normalized before being returned; raw provider payloads are not exposed.
