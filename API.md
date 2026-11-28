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

Multipart form field: `file` (PDF only). Maximum size: 20 MB. Requires `GROQ_API_KEY` or `ANTHROPIC_API_KEY` in the API process environment.

```bash
curl -F "file=@tests/fixtures/rfq_sample.pdf" \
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

## Error format

FastAPI errors use the standard shape:

```json
{"detail": "human-readable message"}
```

Provider errors are normalized before being returned; raw provider payloads are not exposed.
