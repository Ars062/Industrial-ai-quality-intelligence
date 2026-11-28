# Architecture

## Components

```text
              manual trigger        webhook
                    |                  |
              sample file        caller-supplied path
                    |                  |
                    v                  v
              ReadBinaryFile     ReadBinaryFile
                    |                  |
                    v                  v
              Call Vision API    Call Vision API
                    |                  |
                    v                  v
                /vision/predict   /vision/predict
                    |                  |
                    v                  v
         PatchCoreInferenceService (single preprocessing pass)
                    |
        +-----------+-----------+
        |           |           |
   image_path  anomaly_map   overlay
        |           |           |
        +-----------+-----------+
                    |
                    v
             SQLite inspections
```

The RFQ branch is parallel:

```text
uploaded PDF -> PyMuPDF text -> strict JSON schema -> Groq/Anthropic adapter
                                      |
                                      v
                               Pydantic validation
                                      |
                                      v
                    SQLite rfqs + rfq_registry (BEGIN IMMEDIATE)
```

## Vision lifecycle

1. `POST /vision/predict` validates presence, size (20 MB), and extension.
2. `_save_upload()` writes `*.tmp` then `os.replace()` to the final path.
3. `PatchCoreInferenceService.predict_file()`:
   - validates checkpoint availability and compatibility,
   - validates the image before creating output directories,
   - applies the checkpoint's preprocessor transform exactly once,
   - calls the underlying torch model and post-processor directly,
   - writes `anomaly_map` and `overlay` to staged `*.tmp.png` files,
   - atomically publishes all artifacts together.
4. Any failure removes only staged files and directories created during that call.
5. `insert_inspection()` stores paths, score, label, and device.

Errors are normalized as: invalid input → `ValueError`, missing checkpoint → `FileNotFoundError`, load/compatibility/runtime failure → `RuntimeError`. Internal details are logged, not returned to the client.

## RFQ lifecycle

1. `POST /rfq/parse` validates PDF presence, size, and extension.
2. The upload is saved atomically.
3. `extract_pdf_text()` uses PyMuPDF, trims empty pages, and caps text at 24,000 characters.
4. `strict_rfq_schema()` strips Pydantic metadata and marks every property required with `additionalProperties: false`.
5. `GroqAdapter` or `AnthropicAdapter` requests schema-constrained JSON with `temperature=0`, 45s timeout, and one retry.
6. Responses are unwrapped from optional code fences, parsed as JSON, checked for known RFQ fields, and validated into `RFQExtraction`.
7. `insert_rfq()` acquires `BEGIN IMMEDIATE`, checks `rfq_registry`, inserts the row, and relies on triggers as a second line of defense.

Duplicate RFQ numbers are case-insensitive after trimming. A duplicate raises `DuplicateRFQError`, which the API maps to HTTP 409 without overwriting the existing record.

## Database

`src/db/database.py` owns a versioned SQLite schema (`PRAGMA user_version = 1`):

- `inspections` — score, label, artifact paths, device
- `rfqs` — extracted fields plus canonical JSON payload
- `rfq_registry` — normalized RFQ key → canonical RFQ id

Migrations are additive and idempotent. They create missing objects, backfill the registry from existing `rfqs`, replace indexes/triggers only when their SQL differs, and refuse unexpected table schemas. Connections are always closed; exceptions roll back.

The DB path defaults to `results/industrial_ai.db` and can be overridden with `INDUSTRIAL_AI_DB_PATH`.

## n8n

The workflow preserves both original manual triggers and adds webhook paths:

- `POST /webhook/industrial-ai/vision` with `{"imagePath": "..."}`
- `POST /webhook/industrial-ai/rfq` with `{"rfqPath": "..."}`

HTTP nodes use `onError: continueErrorOutput`; webhook paths respond through `Respond to Webhook` success/error nodes. API URLs and project roots come from `INDUSTRIAL_AI_API_URL` and `INDUSTRIAL_AI_PROJECT_ROOT` environment variables.

## Reproducibility

`src/vision/patchcore_service.py` centralizes seeding, dataset root, model construction, and engine construction. Training uses only `train/good`, a synthetic validation split, deterministic cuDNN settings, and a guard against test-split leakage.

`PATCHCORE_REPRODUCIBILITY.md` records the exact fit/evaluate commands and baseline-preservation steps.

## Non-goals

- No deletion of original uploads or historical artifacts.
- No credential storage in code, workflow JSON, or documentation.
- No automatic `.env` loading.
- No migration that rewrites unrelated historical data.
