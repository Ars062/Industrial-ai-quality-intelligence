from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from src.api.main import app
from src.db.database import init_db, insert_inspection, list_inspections, list_rfqs
from src.llm.rfq_parser import parse_rfq_pdf
from src.llm.rfq_schema import RFQExtraction
from src.vision.inference_service import PatchCoreInferenceService
from src.vision.patchcore_service import CHECKPOINT_PATH, PROJECT_ROOT


class FakeMessages:
    def create(self, **kwargs):
        assert kwargs["output_config"]["format"]["type"] == "json_schema"
        payload = json.dumps(
            {
                "rfq_number": "RFQ-2049",
                "buyer": "Acme Manufacturing",
                "supplier": "Precision Components Ltd",
                "part_number": "MN-6-SS",
                "part_name": "M6 Stainless Steel Nut",
                "quantity": 500,
                "currency": "USD",
                "incoterm": "FOB",
            }
        )
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=payload)])


class FakeClient:
    messages = FakeMessages()


def main() -> None:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {CHECKPOINT_PATH}")

    image_path = PROJECT_ROOT / "data" / "mvtec" / "metal_nut" / "test" / "bent" / "000.png"
    service = PatchCoreInferenceService()
    result = service.predict_file(image_path)
    assert service.status()["cuda_available"] is True
    assert 0.0 <= result.pred_score <= 1.0
    assert result.pred_label in (0, 1)
    for value in (result.image_path, result.anomaly_map, result.overlay):
        assert (PROJECT_ROOT / value).is_file()
    print(f"PASS inference score={result.pred_score:.6f} label={result.pred_label} device={result.device}")

    fixture = PROJECT_ROOT / "tests" / "fixtures" / "rfq_sample.pdf"
    if not fixture.is_file():
        raise FileNotFoundError(f"RFQ fixture missing: {fixture}")
    rfq = parse_rfq_pdf(fixture.read_bytes(), client=FakeClient())
    assert rfq.rfq_number == "RFQ-2049"
    assert rfq.quantity == 500
    print(f"PASS rfq number={rfq.rfq_number} quantity={rfq.quantity}")

    unique_number = f"RFQ-SMOKE-{uuid.uuid4().hex[:8].upper()}"
    smoke_rfq = RFQExtraction(**(rfq.model_dump() | {"rfq_number": unique_number}))

    init_db()
    inspection_id = insert_inspection(
        image_path=result.image_path,
        pred_score=result.pred_score,
        pred_label=result.pred_label,
        anomaly_map=result.anomaly_map,
        overlay=result.overlay,
        device=result.device,
    )
    assert any(row["id"] == inspection_id for row in list_inspections(limit=10))
    print(f"PASS database inspection_id={inspection_id}")

    client = TestClient(app)
    with (
        patch("src.api.main.parse_rfq_pdf", return_value=smoke_rfq),
        patch("src.api.main._save_upload", return_value=fixture),
    ):
        first = client.post(
            "/rfq/parse",
            files={"file": ("rfq_sample.pdf", fixture.read_bytes(), "application/pdf")},
        )
    assert first.status_code == 200, first.text
    created = first.json()
    assert created["data"]["rfq_number"] == unique_number
    rfq_id = created["id"]
    assert any(row["id"] == rfq_id for row in list_rfqs(limit=10))
    created_matches = sum(
        1 for row in list_rfqs(limit=500) if row["data"].get("rfq_number") == unique_number
    )
    assert created_matches == 1
    print(f"PASS database rfq_id={rfq_id} unique_rfq={unique_number}")

    with (
        patch("src.api.main.parse_rfq_pdf", return_value=smoke_rfq),
        patch("src.api.main._save_upload", return_value=fixture),
    ):
        duplicate = client.post(
            "/rfq/parse",
            files={"file": ("rfq_sample.pdf", fixture.read_bytes(), "application/pdf")},
        )
    assert duplicate.status_code == 409, duplicate.text
    assert unique_number in duplicate.json()["detail"]
    duplicate_matches = sum(
        1 for row in list_rfqs(limit=500) if row["data"].get("rfq_number") == unique_number
    )
    assert duplicate_matches == 1
    print(f"PASS api duplicate rfq rejected status={duplicate.status_code} rfq={unique_number}")

    health = client.get("/health")
    assert health.status_code == 200 and health.json()["status"] == "ok"
    inspections = client.get("/inspections?limit=5")
    rfqs = client.get("/rfqs?limit=5")
    assert inspections.status_code == 200 and isinstance(inspections.json(), list)
    assert rfqs.status_code == 200 and isinstance(rfqs.json(), list)
    print("PASS api health=/ok inspections=ok rfqs=ok")


if __name__ == "__main__":
    main()
