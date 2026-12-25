"""The only module that talks to Gemini.

`GeminiClient.generate_structured()` sends one prompt and returns a validated Pydantic object plus token usage.
Failure handling (docs/PHASE1_ARCHITECTURE.md §4.1):
  * rate limit (429), server errors (5xx) and timeouts are retried with exponential backoff and jitter;
  * an exhausted *quota* (daily limits, billing) is NOT retried: LLMQuotaError;
  * invalid / schema-violating output gets exactly one re-ask, then LLMSchemaError;
  * there is no fallback answer. A failed call raises a typed error and the caller reports it.
The API key comes from Settings (environment / local .env) and is never logged or put in an error message.
"""
from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from copilot.config import Settings
from copilot.secrets import redact_secrets

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Base class. `code` is stable and safe to show to API clients."""
    code = "llm_error"
    http_status = 502

    def __init__(self, message: str = "") -> None:
        super().__init__(message or self.code)


class LLMConfigError(LLMError):
    code, http_status = "llm_not_configured", 503          # missing key, bad key, unknown model


class LLMQuotaError(LLMError):
    code, http_status = "llm_quota_exhausted", 429         # do not retry; retrying burns time, not quota


class LLMRateLimitError(LLMError):
    code, http_status = "llm_rate_limited", 429


class LLMTimeoutError(LLMError):
    code, http_status = "llm_timeout", 504


class LLMUnavailableError(LLMError):
    code, http_status = "llm_unavailable", 503


class LLMSchemaError(LLMError):
    code, http_status = "llm_invalid_output", 502


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class StructuredResult:
    parsed: BaseModel
    usage: Usage
    model: str


class LLMLike(Protocol):
    """What the agent needs from an LLM. Tests inject a scripted implementation to exercise control flow."""

    def generate_structured(self, *, task: str, system: str, user: str, schema: type[T],
                            temperature: float = 0.0) -> StructuredResult: ...


def _safe(text: str, limit: int = 300) -> str:
    return redact_secrets(str(text))[0][:limit]


def classify_api_error(code: int, payload: Any) -> type[LLMError]:
    """Map an HTTP status and Gemini error payload to one of our typed errors."""
    text = str(payload).lower()
    if code == 429:
        if any(w in text for w in ("perday", "per day", "daily", "billing", "exceeded your current quota")):
            return LLMQuotaError
        return LLMRateLimitError
    if code in (500, 502, 503, 504):
        return LLMTimeoutError if code == 504 else LLMUnavailableError
    if code in (400, 401, 403, 404):
        return LLMConfigError
    return LLMError


class GeminiClient:
    def __init__(self, settings: Settings, client: Any | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.settings = settings
        self._client = client
        self._sleep = sleep

    # ------------------------------------------------------------------ public
    def model_for(self, task: str) -> str:
        s = self.settings
        # classify and memory_extract are small structured tasks: they use the lighter classifier model when one is set;
        # so does the optional evaluation judge (Phase 8, `scripts/run_answer_eval.py --judge`)
        return (s.gemini_model_classifier or s.gemini_model) if task in ("classify", "memory_extract", "judge") else s.gemini_model

    def generate_structured(self, *, task: str, system: str, user: str, schema: type[T],
                            temperature: float = 0.0) -> StructuredResult:
        model = self.model_for(task)
        usage_in = usage_out = 0
        prompt = user
        last_problem = ""
        for attempt in range(2):                                   # one re-ask for invalid output
            text, usage = self._call_with_retries(model, system, prompt, schema, temperature)
            usage_in += usage.input_tokens
            usage_out += usage.output_tokens
            try:
                return StructuredResult(schema.model_validate_json(text), Usage(usage_in, usage_out), model)
            except (ValidationError, ValueError) as exc:
                last_problem = type(exc).__name__
                log.warning("gemini %s: invalid structured output (%s)", task, last_problem)
                prompt = (user + "\n\nYour previous reply was not valid JSON for the required schema. "
                                 "Reply again with only the JSON object.")
        raise LLMSchemaError(f"model output did not match the {schema.__name__} schema ({last_problem})")

    # ------------------------------------------------------------------ internals
    def _get_client(self):
        if self._client is None:
            key = self.settings.gemini_api_key
            if key is None or not key.get_secret_value().strip():
                raise LLMConfigError("GEMINI_API_KEY is not set (add it to your local .env file)")
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=key.get_secret_value(),
                http_options=types.HttpOptions(timeout=int(self.settings.gemini_timeout_s * 1000)))
        return self._client

    def _call_with_retries(self, model: str, system: str, user: str, schema: type[T], temperature: float):
        s = self.settings
        attempt = 0
        while True:
            try:
                return self._call_once(model, system, user, schema, temperature)
            except LLMError as exc:
                retryable = isinstance(exc, (LLMRateLimitError, LLMUnavailableError, LLMTimeoutError))
                if not retryable or attempt >= s.gemini_max_retries:
                    raise
                delay = s.gemini_retry_base_s * (2 ** attempt) * (0.5 + random.random())
                log.warning("gemini %s retry %d/%d in %.1fs (%s)", model, attempt + 1, s.gemini_max_retries, delay, exc.code)
                self._sleep(delay)
                attempt += 1

    def _call_once(self, model: str, system: str, user: str, schema: type[T], temperature: float):
        from google.genai import errors, types

        client = self._get_client()
        config = types.GenerateContentConfig(
            system_instruction=system, temperature=temperature,
            response_mime_type="application/json", response_schema=schema)
        try:
            response = client.models.generate_content(model=model, contents=user, config=config)
        except errors.APIError as exc:
            cls = classify_api_error(int(getattr(exc, "code", 0) or 0), getattr(exc, "message", None) or str(exc))
            raise cls(_safe(f"Gemini API error {getattr(exc, 'code', '?')}: {getattr(exc, 'message', exc)}")) from None
        except Exception as exc:                                    # transport errors (httpx timeouts, connection resets)
            name = type(exc).__name__
            if "timeout" in name.lower():
                raise LLMTimeoutError(f"request timed out ({name})") from None
            if any(w in name.lower() for w in ("connect", "network", "protocol", "remote")):
                raise LLMUnavailableError(f"network error ({name})") from None
            raise
        text = getattr(response, "text", None)
        if not text:
            raise LLMSchemaError("the model returned no content (it may have been blocked or truncated)")
        meta = getattr(response, "usage_metadata", None)
        usage = Usage(int(getattr(meta, "prompt_token_count", 0) or 0), int(getattr(meta, "candidates_token_count", 0) or 0))
        return text, usage
