from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from src.api import main as api_main
from src.cad.geometry import CADGeometryError

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "sample_box.step"

GEOMETRY = {
    "format": "step",
    "bbox_dimensions_mm": {"x_mm": 10.0, "y_mm": 20.0, "z_mm": 30.0},
    "volume_mm3": 6000.0,
    "surface_area_mm2": 2200.0,
    "counts": {"solids": 1, "faces": 6, "edges": 24},
    "geometry_valid": True,
}


class CADAPITests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(api_main.app)

    def test_cad_missing_file_returns_422(self) -> None:
        response = self.client.post("/cad/analyze")
        self.assertEqual(response.status_code, 422)

    def test_cad_upload_failures_are_rejected(self) -> None:
        empty = self.client.post("/cad/analyze", files={"file": ("empty.step", b"", "application/octet-stream")})
        self.assertEqual(empty.status_code, 400)
        with patch.object(api_main, "MAX_CAD_BYTES", 4):
            large = self.client.post(
                "/cad/analyze", files={"file": ("large.step", b"12345", "application/octet-stream")}
            )
        self.assertEqual(large.status_code, 413)
        wrong = self.client.post("/cad/analyze", files={"file": ("sample.txt", b"data", "text/plain")})
        self.assertEqual(wrong.status_code, 400)

    def test_cad_analysis_persists_and_returns_structured_json(self) -> None:
        with (
            patch.object(api_main, "_save_upload", return_value=FIXTURE),
            patch.object(api_main, "analyze_step", return_value=GEOMETRY),
            patch.object(api_main, "insert_cad_analysis", return_value=42) as insert,
        ):
            response = self.client.post(
                "/cad/analyze",
                files={"file": ("sample.step", b"step", "application/octet-stream")},
                data={"nominal_x_mm": "10", "tolerance_x_mm": "0.5"},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["id"], 42)
        self.assertEqual(payload["result"]["dimensional_validation"]["status"], "pass")
        self.assertEqual(
            payload["result"]["user_specification"]["nominal_dimensions_mm"], {"x": 10.0}
        )
        self.assertIn("No physical scan processing", payload["result"]["limitations"][1])
        self.assertEqual(insert.call_args.kwargs["source_file"], payload["source_file"])

    def test_cad_geometry_errors_are_mapped_to_http_errors(self) -> None:
        cases = [
            (CADGeometryError("invalid STEP"), 400),
            (RuntimeError("parser unavailable"), 503),
        ]
        for error, expected_status in cases:
            with self.subTest(error=type(error).__name__):
                with (
                    patch.object(api_main, "_save_upload", return_value=FIXTURE),
                    patch.object(api_main, "analyze_step", side_effect=error),
                ):
                    response = self.client.post(
                        "/cad/analyze", files={"file": ("sample.step", b"step", "application/octet-stream")}
                    )
                self.assertEqual(response.status_code, expected_status)

    def test_cad_invalid_specification_is_rejected(self) -> None:
        response = self.client.post(
            "/cad/analyze",
            files={"file": ("sample.step", b"step", "application/octet-stream")},
            data={"nominal_x_mm": "-1"},
        )
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
