# Runbook

Run commands from the project root. Export `.env` in the same shell that starts the API.

## Start

```bash
source .venv/bin/activate
set -a
source .env
set +a
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Optional dashboard:

```bash
streamlit run src/dashboard/app.py
```

## Verify

```bash
curl -s http://127.0.0.1:8000/health
curl -F "file=@tests/fixtures/sample_box.step" http://127.0.0.1:8000/cad/analyze
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s tests -v
PYTHONDONTWRITEBYTECODE=1 python -B scripts/smoke_test.py
```

Expected smoke output includes `PASS inference`, `PASS rfq`, `PASS database inspection_id`, `PASS database rfq_id`, duplicate rejection with status `409`, and API health checks.

## Stop

Stop the `uvicorn` and `streamlit` processes with `Ctrl+C` in their terminals. No background workers or queues are used.

## Common failures

| Symptom | Cause | Action |
| --- | --- | --- |
| `GROQ_API_KEY is not set` | RFQ provider key not exported | Export the key in the API shell and restart |
| `Unsupported LLM_PROVIDER` | `LLM_PROVIDER` not `groq` or `anthropic` | Fix `.env` and restart |
| `500 Checkpoint missing` | Checkpoint deleted or path changed | Restore `models/patchcore/patchcore_metal_nut.ckpt` or retrain |
| `503 Failed to load PatchCore checkpoint` | Corrupt/incompatible checkpoint | Restore the preserved baseline or retrain with `--seed 42` |
| `400 No extractable text found in PDF` | Scanned/image-only PDF | Use a text PDF or add OCR upstream |
| `409 RFQ '<id>' already exists` | Duplicate RFQ number | Intended behavior; do not delete the existing row |
| `413` upload rejected | File over 20 MB | Split or compress the input |
| `400 CAD analyzer accepts .step or .stp files only` | Non-STEP CAD upload | Export the model as STEP/STP |
| `400 STEP file could not be parsed` | Corrupt or unsupported STEP file | Re-export from the CAD tool using AP214/AP242 |
| `400 STEP file contains no solid geometry` | STEP contains only surfaces/wires | Export solid bodies instead of surfaces |
| Webhook cannot read file | Path visible only to API host | Use a shared path or send the file to the n8n host |

## Database

Default DB: `results/industrial_ai.db`. Override with `INDUSTRIAL_AI_DB_PATH` for isolated runs.

Before changing schema or deleting rows, copy the DB file:

```bash
cp -p results/industrial_ai.db "results/industrial_ai.db.$(date +%Y%m%d%H%M%S).bak"
```

`init_db()` is safe to call repeatedly: it creates missing objects, including `cad_analyses` at schema version 2, backfills `rfq_registry`, and refuses unexpected table schemas. It does not delete historical rows. The pre-CAD migration backup is `results/backups/industrial_ai.db.20261130T124127Z.pre-cad.bak`.

## Artifact safety

- Uploads: `results/uploads/{images,rfqs,cad}/`
- Inference artifacts: `results/inference/`
- Evaluation artifacts: `results/patchcore_metal_nut*/`

Failed inference calls clean up only staged `*.tmp`/`*.tmp.png` files and empty directories created during that call. Do not bulk-delete these roots during normal operation.

## n8n

Import `workflows/n8n_inspection_workflow.json`. Set:

```bash
INDUSTRIAL_AI_PROJECT_ROOT=/absolute/path/to/repo
INDUSTRIAL_AI_API_URL=http://host.docker.internal:8000
```

Manual triggers remain `Vision Trigger` and `RFQ Trigger`. Webhook paths are `industrial-ai/vision` and `industrial-ai/rfq`; both have explicit success and error responses.

## CI note

GitHub Actions installs `requirements.txt`, creates a placeholder checkpoint, and runs the unit tests. No GPU, dataset, API key, or live service is required. The placeholder is only for constructor checks; model loading is mocked in tests.
