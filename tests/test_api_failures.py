from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from src.api import main as api_main
from src.llm.providers import LLMAPIError, LLMTimeoutError, MissingAPIKey, RFQValidationError


class APIFailureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.upload = self.root / "upload.bin"
        self.upload.write_bytes(b"data")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def client(self) -> TestClient:
        return TestClient(api_main.app)

    def test_vision_missing_file_returns_422(self) -> None:
        response = self.client().post("/vision/predict")
        self.assertEqual(response.status_code, 422)

    def test_vision_empty_and_oversize_uploads_are_rejected(self) -> None:
        client = self.client()
        empty = client.post("/vision/predict", files={"file": ("empty.png", b"", "image/png")})
        self.assertEqual(empty.status_code, 400)
        with patch.object(api_main, "MAX_IMAGE_BYTES", 4):
            large = client.post("/vision/predict", files={"file": ("large.png", b"12345", "image/png")})
        self.assertEqual(large.status_code, 413)

    def test_vision_unsupported_extension_is_rejected(self) -> None:
        response = self.client().post("/vision/predict", files={"file": ("sample.txt", b"data", "text/plain")})
        self.assertEqual(response.status_code, 400)

    def test_vision_service_failures_are_mapped_to_http_errors(self) -> None:
        cases = [
            (RuntimeError("inference unavailable"), 503),
            (FileNotFoundError("checkpoint missing"), 500),
            (ValueError("invalid image"), 400),
        ]
        for error, expected_status in cases:
            with self.subTest(error=type(error).__name__):
                with (
                    patch.object(api_main, "_save_upload", return_value=self.upload),
                    patch.object(api_main, "get_service") as get_service,
                ):
                    get_service.return_value.predict_file.side_effect = error
                    response = self.client().post(
                        "/vision/predict", files={"file": ("sample.png", b"image", "image/png")}
                    )
                self.assertEqual(response.status_code, expected_status)

    def test_rfq_upload_failures_are_rejected(self) -> None:
        client = self.client()
        missing = client.post("/rfq/parse")
        self.assertEqual(missing.status_code, 422)
        empty = client.post("/rfq/parse", files={"file": ("empty.pdf", b"", "application/pdf")})
        self.assertEqual(empty.status_code, 400)
        with patch.object(api_main, "MAX_PDF_BYTES", 4):
            large = client.post("/rfq/parse", files={"file": ("large.pdf", b"12345", "application/pdf")})
        self.assertEqual(large.status_code, 413)
        wrong_type = client.post("/rfq/parse", files={"file": ("rfq.png", b"data", "image/png")})
        self.assertEqual(wrong_type.status_code, 400)

    def test_rfq_provider_failures_are_mapped_to_http_errors(self) -> None:
        cases = [
            (MissingAPIKey("missing key"), 503),
            (LLMTimeoutError("provider timed out"), 504),
            (RFQValidationError("bad response"), 422),
            (LLMAPIError("provider failed"), 502),
            (ValueError("no text"), 400),
            (RuntimeError("unexpected"), 502),
        ]
        for error, expected_status in cases:
            with self.subTest(error=type(error).__name__):
                with (
                    patch.object(api_main, "_save_upload", return_value=self.upload),
                    patch.object(api_main, "parse_rfq_pdf", side_effect=error),
                ):
                    response = self.client().post(
                        "/rfq/parse", files={"file": ("rfq.pdf", b"pdf", "application/pdf")}
                    )
                self.assertEqual(response.status_code, expected_status)


    def test_upload_save_is_atomic_and_leaves_no_staged_files(self) -> None:
        upload_root = self.root / "uploads"
        with patch.object(api_main, "UPLOAD_ROOT", upload_root):
            saved = api_main._save_upload(b"document", ".pdf", "rfqs")
        self.assertTrue(saved.is_file())
        self.assertEqual(saved.read_bytes(), b"document")
        self.assertEqual(list(upload_root.rglob("*.tmp")), [])

        with (
            patch.object(api_main, "UPLOAD_ROOT", upload_root),
            patch.object(Path, "write_bytes", side_effect=OSError("write failed")),
        ):
            with self.assertRaises(OSError):
                api_main._save_upload(b"document", ".pdf", "rfqs")
        self.assertEqual(list(upload_root.rglob("*.tmp")), [])
        self.assertTrue(saved.is_file())


if __name__ == "__main__":
    unittest.main()
