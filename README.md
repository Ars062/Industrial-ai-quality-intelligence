# Industrial AI Prototype

A compact, portfolio-ready industrial AI demo with three workflows:

1. **Visual inspection** — Anomalib PatchCore scores manufacturing images and writes anomaly maps/overlays.
2. **RFQ extraction** — PDF text is extracted with PyMuPDF and converted to strict JSON through Groq or Anthropic.
3. **CAD Intelligence** — STEP geometry is parsed with OCP/Open CASCADE, measured, and validated against user-supplied nominal dimensions and tolerances.

The FastAPI service persists all three workflows in SQLite, a Streamlit dashboard exposes them, and an importable n8n workflow provides both manual triggers and webhook entry points.

## Watch demo

[Watch the end-to-end demo](https://drive.google.com/file/d/1CVGiusdT6vDW1TIZh5rmjzvELrhwlm4t/view?usp=sharing)

## Repository map

| Path | Purpose |
| --- | --- |
| `src/api/main.py` | FastAPI app and HTTP error mapping |
| `src/vision/` | PatchCore training, evaluation, and inference service |
| `src/llm/` | RFQ schema, PDF parsing, and provider adapters |
| `src/cad/` | STEP geometry parsing and dimensional validation |
| `src/db/database.py` | SQLite schema, migrations, and duplicate-safe writes |
| `src/dashboard/app.py` | Streamlit UI |
| `scripts/smoke_test.py` | End-to-end smoke check |
| `tests/` | Unit tests for inference, API failures, DB, LLM, and n8n graph |
| `workflows/n8n_inspection_workflow.json` | Import-ready n8n workflow |
| `PATCHCORE_REPRODUCIBILITY.md` | Deterministic fit/evaluate instructions |

See also: [ARCHITECTURE.md](ARCHITECTURE.md), [API.md](API.md), [RUNBOOK.md](RUNBOOK.md), [CAD_INTELLIGENCE.md](CAD_INTELLIGENCE.md), and [workflows/README.md](workflows/README.md).

## Requirements

- Python 3.12
- CUDA-capable GPU is strongly recommended for inference/training
- MVTec AD `metal_nut` dataset under `data/mvtec/metal_nut/`
- A PatchCore checkpoint at `models/patchcore/patchcore_metal_nut.ckpt` (train one with the command below if needed)
- An API key only for live RFQ parsing; smoke tests use a fake provider client

Large datasets, checkpoints, and runtime artifacts are intentionally not committed.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

The code **does not** auto-load `.env`. Export it in the shell that starts the API:

```bash
set -a
source .env
set +a
```

Place the dataset here:

```text
data/mvtec/metal_nut/
  train/good/
  test/{good,bent,color,flip,scratch}/
  ground_truth/{bent,color,flip,scratch}/
```

If no checkpoint is available, fit a deterministic one:

```bash
PYTHONDONTWRITEBYTECODE=1 python -B src/vision/train_patchcore.py \
  --seed 42 \
  --checkpoint models/patchcore/patchcore_metal_nut.ckpt
```

The preserved working checkpoint and baseline artifacts are never deleted by this project.

## Run locally

Terminal 1 — API:

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 — dashboard:

```bash
streamlit run src/dashboard/app.py
```

Open `http://127.0.0.1:8501` and keep the API base URL at `http://127.0.0.1:8000`.

## API endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Service status, provider, and DB path |
| `POST` | `/vision/predict` | Upload image, return score, Normal/Defective prediction, and artifacts |
| `POST` | `/rfq/parse` | Upload PDF, return structured RFQ JSON |
| `POST` | `/cad/analyze` | Upload STEP/STP, return measured geometry and dimensional validation |
| `GET` | `/inspections?limit=50` | Recent inspection records |
| `GET` | `/rfqs?limit=50` | Recent RFQ records |
| `GET` | `/cad/analyses?limit=50` | Recent CAD analysis records |

Full request/response examples and status-code semantics are in [API.md](API.md). The dashboard displays predictions as `Normal` or `Defective`; the API also returns `pred_label_text` while preserving numeric `pred_label`.

## n8n workflow

Import `workflows/n8n_inspection_workflow.json` via **Workflows → Import from File**. It contains:

- `Vision Trigger` and `RFQ Trigger` manual nodes (preserved)
- `Vision Webhook`: `POST /webhook/industrial-ai/vision`
- `RFQ Webhook`: `POST /webhook/industrial-ai/rfq`
- Success and error response branches for both webhooks

Set these in the n8n runtime environment:

```bash
INDUSTRIAL_AI_PROJECT_ROOT=/absolute/path/to/repo
INDUSTRIAL_AI_API_URL=http://host.docker.internal:8000
```

No machine-specific paths or API keys are embedded in the workflow. Details: [workflows/README.md](workflows/README.md).

## Verification

```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s tests -v
PYTHONDONTWRITEBYTECODE=1 python -B scripts/smoke_test.py
```

Verified in the development environment:

- **50 unit tests passed**
- Smoke test passed with `inspection_id=32`, `rfq_id=20`, one unique RFQ (`RFQ-SMOKE-CAFFF0C4`), duplicate upload rejected with HTTP 409, and all API health checks OK
- Vision smoke result: `score=0.877231`, `label=1` (`Defective`), `device=cuda`

CI runs the unit tests with a placeholder checkpoint because inference loading is mocked there; the smoke test requires the real checkpoint, dataset, and GPU.

## Safety and cleanup behavior

- Uploads are written to temporary files and atomically renamed.
- PatchCore artifacts are staged and only published after successful generation.
- On failure, only newly created staged files and empty directories are removed.
- Original uploads, historical artifacts, datasets, checkpoints, and existing results are never deleted.
- Default API duplicate RFQ numbers are rejected case-insensitively with HTTP 409 and no overwrite; the dashboard sends `force_new=true` so repeated PDF uploads create new rows while preserving old ones.

## Known limitations

- Single-category demo (`metal_nut`) rather than a multi-line MES integration.
- SQLite is local; no authentication or multi-tenant isolation.
- LLM keys are read from the shell environment, not from a file.
- Webhook file paths must be readable by the n8n runtime, not just by the API host.
