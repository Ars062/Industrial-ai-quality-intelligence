from __future__ import annotations

import json
from typing import Any

import pymupdf
from pydantic import ValidationError

from src.llm.providers import (
    RFQValidationError,
    adapter_for_client,
    build_client,
    configured_provider,
    strict_rfq_schema,
)
from src.llm.rfq_schema import RFQExtraction

SYSTEM_PROMPT = (
    "You extract purchase request data from manufacturing RFQ documents. "
    "Return only valid JSON that matches the supplied schema. "
    "Use null for values that are absent. Do not invent values. "
    "Keep dates as they appear in the document."
)


def extract_pdf_text(pdf_bytes: bytes, *, max_chars: int = 24000) -> str:
    if not pdf_bytes:
        raise ValueError("PDF is empty.")
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        pages = [page.get_text("text") for page in document]
    text = "\n".join(part for part in pages if part and part.strip()).strip()
    if not text:
        raise ValueError("No extractable text found in PDF.")
    return text[:max_chars]


def _unwrap_json(value: str) -> str:
    text = value.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start : end + 1]
    return text


def _parse_response(payload: str) -> RFQExtraction:
    raw = _unwrap_json(payload)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RFQValidationError("LLM response was not valid JSON.") from exc
    if not isinstance(data, dict):
        raise RFQValidationError("LLM response was not a JSON object.")
    known_fields = set(RFQExtraction.model_fields)
    if not known_fields.intersection(data):
        raise RFQValidationError("LLM response did not contain RFQ fields.")
    try:
        return RFQExtraction.model_validate(data)
    except ValidationError as exc:
        raise RFQValidationError("LLM response did not match the RFQ schema.") from exc


def parse_rfq_text(
    text: str,
    *,
    client: Any | None = None,
    model: str | None = None,
    provider: str | None = None,
) -> RFQExtraction:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("RFQ text is empty.")
    active_provider = provider or configured_provider()
    active_client = client if client is not None else build_client(active_provider)
    adapter = adapter_for_client(active_client, active_provider)
    payload = adapter.create_json(
        client=active_client,
        system=SYSTEM_PROMPT,
        user_text=f"RFQ DOCUMENT TEXT:\n{cleaned}",
        schema=strict_rfq_schema(),
        model=model,
    )
    return _parse_response(payload)


def parse_rfq_pdf(
    pdf_bytes: bytes,
    *,
    client: Any | None = None,
    model: str | None = None,
    provider: str | None = None,
    max_text_chars: int = 24000,
) -> RFQExtraction:
    text = extract_pdf_text(pdf_bytes, max_chars=max_text_chars)
    return parse_rfq_text(text, client=client, model=model, provider=provider)
