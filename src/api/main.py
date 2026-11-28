from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from src.db.database import (
    DuplicateRFQError,
    init_db,
    insert_inspection,
    insert_rfq,
    list_inspections,
    list_rfqs,
    resolve_db_path,
)
from src.llm.providers import (
    LLMAPIError,
    LLMTimeoutError,
    MissingAPIKey,
    RFQValidationError,
    configured_provider,
)
from src.llm.rfq_parser import parse_rfq_pdf
from src.llm.rfq_schema import RFQExtraction
from src.vision.inference_service import ALLOWED_IMAGE_SUFFIXES, get_service
from src.vision.patchcore_service import PROJECT_ROOT, RESULTS_ROOT

MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_PDF_BYTES = 20 * 1024 * 1024
UPLOAD_ROOT = RESULTS_ROOT / "uploads"


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Industrial AI Prototype API",
    version="0.1.0",
    lifespan=lifespan,
)


class VisionPrediction(BaseModel):
    id: int
    image_path: str
    pred_score: float
    pred_label: int
    anomaly_map: str
    overlay: str
    device: str


class RFQResponse(BaseModel):
    id: int
    data: RFQExtraction


def _save_upload(data: bytes, suffix: str, kind: str) -> Path:
    directory = UPLOAD_ROOT / kind
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{uuid.uuid4().hex}{suffix}"
    staged = path.with_name(f"{path.name}.tmp")
    try:
        staged.write_bytes(data)
        os.replace(staged, path)
    except Exception:
        staged.unlink(missing_ok=True)
        raise
    return path


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "vision": get_service().status(),
        "llm_provider": configured_provider(),
        "database": _relative(resolve_db_path()),
    }


@app.post("/vision/predict", response_model=VisionPrediction)
def vision_predict(file: UploadFile = File(...)) -> VisionPrediction:
    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds 20 MB.")

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_IMAGE_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"Unsupported image extension: {suffix or '<none>'}")

    source = _save_upload(data, suffix, "images")
    try:
        result = get_service().predict_file(source)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    record_id = insert_inspection(
        image_path=result.image_path,
        pred_score=result.pred_score,
        pred_label=result.pred_label,
        anomaly_map=result.anomaly_map,
        overlay=result.overlay,
        device=result.device,
    )
    return VisionPrediction(
        id=record_id,
        image_path=result.image_path,
        pred_score=result.pred_score,
        pred_label=result.pred_label,
        anomaly_map=result.anomaly_map,
        overlay=result.overlay,
        device=result.device,
    )


@app.post("/rfq/parse", response_model=RFQResponse)
def rfq_parse(file: UploadFile = File(...)) -> RFQResponse:
    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded PDF exceeds 20 MB.")

    suffix = Path(file.filename or "").suffix.lower()
    if suffix != ".pdf":
        raise HTTPException(status_code=400, detail="RFQ parser accepts PDF files only.")

    source = _save_upload(data, suffix, "rfqs")
    try:
        record = parse_rfq_pdf(data)
    except MissingAPIKey as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except RFQValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LLMAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="RFQ parsing failed.") from exc

    try:
        record_id = insert_rfq(source_file=_relative(source), record=record.model_dump())
    except DuplicateRFQError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return RFQResponse(id=record_id, data=record)


@app.get("/inspections")
def inspections(limit: int = 50) -> list[dict[str, Any]]:
    return list_inspections(limit=limit)


@app.get("/rfqs")
def rfqs(limit: int = 50) -> list[dict[str, Any]]:
    return list_rfqs(limit=limit)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
