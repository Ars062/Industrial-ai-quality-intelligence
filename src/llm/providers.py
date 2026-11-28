from __future__ import annotations

import os
from typing import Any, Protocol

from groq import APIConnectionError, APIError, APITimeoutError, Groq, RateLimitError

from src.llm.rfq_schema import RFQExtraction

DEFAULT_PROVIDER = "groq"
PROVIDERS = ("groq", "anthropic")
GROQ_MODEL = "openai/gpt-oss-20b"
ANTHROPIC_MODEL = "claude-sonnet-4-6"
REQUEST_TIMEOUT_SECONDS = 45.0
MAX_OUTPUT_TOKENS = 2000
SCHEMA_NAME = "rfq_extraction"


class MissingAPIKey(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


class LLMAPIError(LLMError):
    pass


class LLMTimeoutError(LLMError):
    pass


class RFQValidationError(ValueError):
    pass


class UnsupportedProvider(ValueError):
    pass


def configured_provider() -> str:
    provider = os.environ.get("LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    if provider not in PROVIDERS:
        raise UnsupportedProvider(
            f"Unsupported LLM_PROVIDER '{provider}'. Expected one of: {', '.join(PROVIDERS)}."
        )
    return provider


def provider_model(provider: str) -> str:
    if provider == "groq":
        return os.environ.get("GROQ_MODEL") or GROQ_MODEL
    if provider == "anthropic":
        return os.environ.get("ANTHROPIC_MODEL") or ANTHROPIC_MODEL
    raise UnsupportedProvider(f"Unsupported LLM provider: {provider}")


def build_client(provider: str | None = None, api_key: str | None = None) -> Any:
    active = provider or configured_provider()
    if active == "groq":
        key = api_key or os.environ.get("GROQ_API_KEY")
        if not key:
            raise MissingAPIKey(
                "GROQ_API_KEY is not set. Export it in the shell before calling the RFQ parser."
            )
        return Groq(api_key=key, timeout=REQUEST_TIMEOUT_SECONDS, max_retries=1)
    if active == "anthropic":
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise MissingAPIKey(
                "ANTHROPIC_API_KEY is not set. Export it in the shell before calling the RFQ parser."
            )
        from anthropic import Anthropic

        return Anthropic(api_key=key, timeout=REQUEST_TIMEOUT_SECONDS, max_retries=1)
    raise UnsupportedProvider(f"Unsupported LLM provider: {active}")


def _strip_schema_metadata(value: Any) -> Any:
    if isinstance(value, list):
        return [_strip_schema_metadata(item) for item in value]
    if isinstance(value, dict):
        return {
            key: _strip_schema_metadata(item)
            for key, item in value.items()
            if key not in {"title", "default", "examples"}
        }
    return value


def _enforce_object_requirements(value: Any) -> Any:
    if isinstance(value, list):
        for item in value:
            _enforce_object_requirements(item)
        return value
    if isinstance(value, dict):
        properties = value.get("properties")
        if isinstance(properties, dict):
            value["required"] = list(properties.keys())
            value["additionalProperties"] = False
        for item in value.values():
            _enforce_object_requirements(item)
    return value


def strict_rfq_schema() -> dict[str, Any]:
    schema = _strip_schema_metadata(RFQExtraction.model_json_schema())
    return _enforce_object_requirements(schema)


def _groq_response_text(response: Any) -> str:
    choices = getattr(response, "choices", None) or []
    if not choices:
        raise RFQValidationError("Groq returned no completion choices.")
    choice = choices[0]
    if getattr(choice, "finish_reason", None) == "length":
        raise RFQValidationError("Groq response was truncated.")
    message = getattr(choice, "message", None)
    content = getattr(message, "content", "")
    if isinstance(content, list):
        parts = [getattr(block, "text", "") for block in content]
        content = "".join(part for part in parts if part)
    if not isinstance(content, str) or not content.strip():
        raise RFQValidationError("Groq returned an empty response.")
    return content


def _anthropic_response_text(response: Any) -> str:
    blocks = getattr(response, "content", None) or []
    parts: list[str] = []
    for block in blocks:
        text = getattr(block, "text", None)
        if text:
            parts.append(text)
    content = "".join(parts)
    if not content.strip():
        raise RFQValidationError("Anthropic returned an empty response.")
    return content


class LLMAdapter(Protocol):
    name: str

    def create_json(
        self,
        *,
        client: Any,
        system: str,
        user_text: str,
        schema: dict[str, Any],
        model: str | None = None,
    ) -> str: ...


class GroqAdapter:
    name = "groq"

    def create_json(
        self,
        *,
        client: Any,
        system: str,
        user_text: str,
        schema: dict[str, Any],
        model: str | None = None,
    ) -> str:
        try:
            response = client.chat.completions.create(
                model=model or provider_model(self.name),
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_text},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": SCHEMA_NAME,
                        "strict": True,
                        "schema": schema,
                    },
                },
                temperature=0,
                max_completion_tokens=MAX_OUTPUT_TOKENS,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except APITimeoutError as exc:
            raise LLMTimeoutError("Groq request timed out.") from exc
        except (APIConnectionError, RateLimitError, APIError) as exc:
            raise LLMAPIError(f"Groq API error ({type(exc).__name__}).") from exc
        except Exception as exc:
            raise LLMAPIError(f"Groq request failed ({type(exc).__name__}).") from exc
        return _groq_response_text(response)


class AnthropicAdapter:
    name = "anthropic"

    def create_json(
        self,
        *,
        client: Any,
        system: str,
        user_text: str,
        schema: dict[str, Any],
        model: str | None = None,
    ) -> str:
        try:
            response = client.messages.create(
                model=model or provider_model(self.name),
                max_tokens=MAX_OUTPUT_TOKENS,
                system=system,
                messages=[{"role": "user", "content": user_text}],
                output_config={
                    "format": {
                        "type": "json_schema",
                        "schema": schema,
                    }
                },
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            error_name = type(exc).__name__
            if "Timeout" in error_name:
                raise LLMTimeoutError("Anthropic request timed out.") from exc
            raise LLMAPIError(f"Anthropic API error ({error_name}).") from exc
        return _anthropic_response_text(response)


def adapter_for_client(client: Any, provider: str | None = None) -> LLMAdapter:
    if hasattr(client, "chat") and hasattr(client.chat, "completions"):
        return GroqAdapter()
    if hasattr(client, "messages") and hasattr(client.messages, "create"):
        return AnthropicAdapter()
    active = provider or configured_provider()
    if active == "groq":
        return GroqAdapter()
    if active == "anthropic":
        return AnthropicAdapter()
    raise UnsupportedProvider(f"Unsupported LLM client interface for provider: {active}")
