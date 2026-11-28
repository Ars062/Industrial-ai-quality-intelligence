from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from groq import APIError, APITimeoutError

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.llm.providers import (
    SCHEMA_NAME,
    LLMAPIError,
    LLMTimeoutError,
    MissingAPIKey,
    RFQValidationError,
    build_client,
    configured_provider,
    provider_model,
    strict_rfq_schema,
)
from src.llm.rfq_parser import parse_rfq_text
from src.llm.rfq_schema import RFQExtraction


class FakeCompletions:
    def __init__(self, payload: str | None = None, error: Exception | None = None) -> None:
        self.payload = payload
        self.error = error
        self.captured: dict[str, object] | None = None

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.captured = kwargs
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.payload),
                    finish_reason="stop",
                )
            ]
        )


class FakeGroqClient:
    def __init__(self, payload: str | None = None, error: Exception | None = None) -> None:
        self.completions = FakeCompletions(payload, error)
        self.chat = SimpleNamespace(completions=self.completions)


def valid_payload() -> str:
    return json.dumps(
        {
            "rfq_number": "RFQ-2049",
            "buyer": "Acme Manufacturing",
            "part_number": "MN-6-SS",
            "quantity": 500,
            "currency": "USD",
            "quality_requirements": ["ISO 9001"],
        }
    )


class GroqAdapterTests(unittest.TestCase):
    def test_configuration_defaults_to_groq(self) -> None:
        with patch.dict(os.environ, {"LLM_PROVIDER": "groq"}):
            self.assertEqual(configured_provider(), "groq")
        self.assertTrue(provider_model("groq"))

    def test_strict_schema_has_required_fields_and_no_metadata(self) -> None:
        schema = strict_rfq_schema()
        self.assertEqual(set(schema["required"]), set(RFQExtraction.model_fields))
        self.assertFalse(schema["additionalProperties"])

        def check(node: object) -> None:
            if isinstance(node, list):
                for item in node:
                    check(item)
            elif isinstance(node, dict):
                self.assertNotIn("title", node)
                self.assertNotIn("default", node)
                for item in node.values():
                    check(item)

        check(schema)

    def test_mocked_groq_extraction(self) -> None:
        client = FakeGroqClient(valid_payload())
        record = parse_rfq_text("RFQ text", client=client)
        self.assertEqual(record.rfq_number, "RFQ-2049")
        self.assertEqual(record.quantity, 500)
        captured = client.completions.captured
        self.assertIsNotNone(captured)
        assert captured is not None
        self.assertEqual(captured["model"], provider_model("groq"))
        response_format = captured["response_format"]
        assert isinstance(response_format, dict)
        self.assertEqual(response_format["type"], "json_schema")
        json_schema = response_format["json_schema"]
        assert isinstance(json_schema, dict)
        self.assertTrue(json_schema["strict"])
        self.assertEqual(json_schema["name"], SCHEMA_NAME)
        messages = captured["messages"]
        assert isinstance(messages, list)
        self.assertEqual([message["role"] for message in messages], ["system", "user"])

    def test_malformed_json_is_rejected(self) -> None:
        with self.assertRaises(RFQValidationError):
            parse_rfq_text("RFQ text", client=FakeGroqClient("not json"))

    def test_missing_rfq_fields_are_rejected(self) -> None:
        with self.assertRaises(RFQValidationError):
            parse_rfq_text("RFQ text", client=FakeGroqClient(json.dumps({"unknown": 1})))

    def test_timeout_is_wrapped(self) -> None:
        request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        client = FakeGroqClient(error=APITimeoutError(request))
        with self.assertRaises(LLMTimeoutError):
            parse_rfq_text("RFQ text", client=client)

    def test_api_error_is_wrapped_without_details(self) -> None:
        request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        client = FakeGroqClient(error=APIError("sensitive-detail", request, body=None))
        with self.assertRaises(LLMAPIError) as context:
            parse_rfq_text("RFQ text", client=client)
        self.assertNotIn("sensitive-detail", str(context.exception))


    def test_provider_response_shapes_are_rejected(self) -> None:
        empty_choices = SimpleNamespace(choices=[])
        truncated = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=valid_payload()), finish_reason="length")]
        )
        empty_content = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=None), finish_reason="stop")]
        )
        for response in (empty_choices, truncated, empty_content):
            with self.subTest(response=response):
                client = SimpleNamespace(
                    chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response))
                )
                with self.assertRaises(RFQValidationError):
                    parse_rfq_text("RFQ text", client=client)

    def test_non_object_and_schema_mismatch_responses_are_rejected(self) -> None:
        bad_payloads = ("[]", json.dumps({"rfq_number": "RFQ-1", "quantity": "many"}))
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(RFQValidationError):
                    parse_rfq_text("RFQ text", client=FakeGroqClient(payload))

    def test_missing_api_key_and_generic_provider_errors_are_normalized(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(MissingAPIKey):
                build_client("groq")

        client = FakeGroqClient(error=RuntimeError("sensitive-detail"))
        with self.assertRaises(LLMAPIError) as context:
            parse_rfq_text("RFQ text", client=client)
        self.assertIn("RuntimeError", str(context.exception))
        self.assertNotIn("sensitive-detail", str(context.exception))


if __name__ == "__main__":
    unittest.main()
