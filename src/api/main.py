from __future__ import annotations

import math
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from src.cad.geometry import (
    ALLOWED_CAD_SUFFIXES,
    MAX_CAD_BYTES as CAD_MAX_BYTES,
    CADGeometryError,
    analyze_step,
)
from src.cad.validation import validate_dimensions
from src.db.database import (
    DuplicateRFQError,
    init_db,
    insert_cad_analysis,
    insert_inspection,
    insert_rfq,
    insert_rfq_new_id,
    list_cad_analyses,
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
MAX_CAD_BYTES = CAD_MAX_BYTES
UPLOAD_ROOT = RESULTS_ROOT / "uploads"
PRED_LABEL_TEXT = {0: "Normal", 1: "Defective"}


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
    pred_label_text: str
    anomaly_map: str
    overlay: str
    device: str


class RFQResponse(BaseModel):
    id: int
    data: RFQExtraction


class CADAnalysisResponse(BaseModel):
    id: int
    source_file: str
    result: dict[str, Any]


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
        pred_label_text=PRED_LABEL_TEXT.get(result.pred_label, "Unknown"),
        anomaly_map=result.anomaly_map,
        overlay=result.overlay,
        device=result.device,
    )


@app.post("/rfq/parse", response_model=RFQResponse)
def rfq_parse(file: UploadFile = File(...), force_new: bool = Form(False)) -> RFQResponse:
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
        if force_new:
            record_id = insert_rfq_new_id(source_file=_relative(source), record=record.model_dump())
        else:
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


@app.post("/cad/analyze", response_model=CADAnalysisResponse)
def cad_analyze(
    file: UploadFile = File(...),
    nominal_x_mm: float | None = Form(default=None),
    nominal_y_mm: float | None = Form(default=None),
    nominal_z_mm: float | None = Form(default=None),
    tolerance_x_mm: float | None = Form(default=None),
    tolerance_y_mm: float | None = Form(default=None),
    tolerance_z_mm: float | None = Form(default=None),
) -> CADAnalysisResponse:
    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded CAD file is empty.")
    if len(data) > MAX_CAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded CAD file exceeds 25 MB.")

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_CAD_SUFFIXES:
        raise HTTPException(status_code=400, detail="CAD analyzer accepts .step or .stp files only.")

    nominal_values = {
        "x": nominal_x_mm,
        "y": nominal_y_mm,
        "z": nominal_z_mm,
    }
    tolerance_values = {
        "x": tolerance_x_mm,
        "y": tolerance_y_mm,
        "z": tolerance_z_mm,
    }
    nominal_dimensions = {}
    tolerances = {}
    for axis, value in nominal_values.items():
        if value is None:
            continue
        if not math.isfinite(value) or value <= 0:
            raise HTTPException(status_code=400, detail=f"Nominal dimension {axis} must be a positive finite number.")
        nominal_dimensions[axis] = value
    for axis, value in tolerance_values.items():
        if value is None:
            continue
        if not math.isfinite(value) or value < 0:
            raise HTTPException(status_code=400, detail=f"Tolerance {axis} must be a non-negative finite number.")
        tolerances[axis] = value
    for axis in nominal_dimensions:
        tolerances.setdefault(axis, 0.0)

    source = _save_upload(data, suffix, "cad")
    try:
        geometry = analyze_step(source)
    except CADGeometryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    result = {
        "source_file": _relative(source),
        "measured_geometry": geometry,
        "user_specification": {
            "nominal_dimensions_mm": nominal_dimensions,
            "tolerances_mm": tolerances,
        },
        "dimensional_validation": validate_dimensions(geometry, nominal_dimensions, tolerances),
        "limitations": [
            "STEP geometry alone cannot detect physical manufacturing defects.",
            "No physical scan processing or CAD-to-scan comparison is included in this phase.",
        ],
    }
    record_id = insert_cad_analysis(source_file=result["source_file"], result=result)
    return CADAnalysisResponse(id=record_id, source_file=result["source_file"], result=result)


@app.get("/cad/analyses")
def cad_analyses(limit: int = 50) -> list[dict[str, Any]]:
    return list_cad_analyses(limit=limit)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
