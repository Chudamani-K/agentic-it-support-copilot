"""GeminiClient behavior against a fake genai client (no network, no key)."""
import json
from types import SimpleNamespace

import pytest
from google.genai import errors

from copilot.agents.schemas import ClassifyOut
from copilot.config import Settings
from copilot.llm.gemini import (GeminiClient, LLMConfigError, LLMQuotaError, LLMRateLimitError, LLMSchemaError,
                                LLMTimeoutError, LLMUnavailableError, classify_api_error)

OK = json.dumps({"route": "internal_it", "memory_query": False, "reason": "x"})


def resp(text=OK, p=11, c=7):
    return SimpleNamespace(text=text, usage_metadata=SimpleNamespace(prompt_token_count=p, candidates_token_count=c))


class FakeGenai:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.models = SimpleNamespace(generate_content=self._gen)

    def _gen(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        item = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(item, Exception):
            raise item
        return item


def client(fake, **settings):
    sleeps = []
    s = Settings(_env_file=None, gemini_retry_base_s=0.0, **settings)
    return GeminiClient(s, client=fake, sleep=sleeps.append), sleeps


def call(c):
    return c.generate_structured(task="classify", system="sys", user="q", schema=ClassifyOut)


def api_error(code, status="", msg="boom"):
    cls = errors.ServerError if code >= 500 else errors.ClientError
    return cls(code, {"error": {"code": code, "message": msg, "status": status}})


def test_success_returns_validated_object_and_token_usage():
    fake = FakeGenai(resp())
    c, _ = client(fake)
    res = call(c)
    assert isinstance(res.parsed, ClassifyOut) and res.parsed.route == "internal_it"
    assert (res.usage.input_tokens, res.usage.output_tokens) == (11, 7)
    cfg = fake.calls[0]["config"]
    assert cfg.response_mime_type == "application/json" and cfg.system_instruction == "sys" and cfg.temperature == 0.0


def test_classifier_uses_the_cheap_model_and_other_tasks_the_main_model():
    fake = FakeGenai(resp(json.dumps({"passed": True})))
    c, _ = client(fake, gemini_model="main-model", gemini_model_classifier="lite-model")
    assert c.model_for("classify") == "lite-model" and c.model_for("generate_answer") == "main-model"
    c2, _ = client(fake, gemini_model="main-model", gemini_model_classifier=None)
    assert c2.model_for("classify") == "main-model"


def test_rate_limit_is_retried_with_backoff_then_succeeds():
    fake = FakeGenai(api_error(429, "RESOURCE_EXHAUSTED", "Too many requests per minute"), api_error(503), resp())
    c, sleeps = client(fake)
    assert call(c).parsed.route == "internal_it"
    assert len(fake.calls) == 3 and len(sleeps) == 2


def test_rate_limit_that_never_clears_raises_after_the_retry_budget():
    fake = FakeGenai(api_error(429, "RESOURCE_EXHAUSTED", "rate limit"))
    c, sleeps = client(fake, gemini_max_retries=2)
    with pytest.raises(LLMRateLimitError):
        call(c)
    assert len(fake.calls) == 3 and len(sleeps) == 2


def test_exhausted_quota_is_not_retried():
    fake = FakeGenai(api_error(429, "RESOURCE_EXHAUSTED", "You exceeded your current quota; GenerateRequestsPerDay limit"))
    c, sleeps = client(fake)
    with pytest.raises(LLMQuotaError):
        call(c)
    assert len(fake.calls) == 1 and sleeps == []


def test_server_error_then_unavailable():
    fake = FakeGenai(api_error(503, "UNAVAILABLE"))
    c, _ = client(fake, gemini_max_retries=1)
    with pytest.raises(LLMUnavailableError):
        call(c)
    assert len(fake.calls) == 2


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_bad_request_key_or_model_is_a_config_error_and_not_retried(code):
    fake = FakeGenai(api_error(code, "INVALID_ARGUMENT"))
    c, sleeps = client(fake)
    with pytest.raises(LLMConfigError):
        call(c)
    assert len(fake.calls) == 1 and sleeps == []


def test_timeout_is_retried_then_reported():
    class ReadTimeout(Exception):
        pass
    fake = FakeGenai(ReadTimeout("t"))
    c, _ = client(fake, gemini_max_retries=1)
    with pytest.raises(LLMTimeoutError):
        call(c)
    assert len(fake.calls) == 2


def test_invalid_json_gets_exactly_one_reask_then_fails():
    fake = FakeGenai(resp("not json"), resp(json.dumps({"route": "weird"})))
    c, _ = client(fake)
    with pytest.raises(LLMSchemaError):
        call(c)
    assert len(fake.calls) == 2 and "not valid JSON" in fake.calls[1]["contents"]


def test_invalid_json_then_valid_json_succeeds_and_usage_is_summed():
    fake = FakeGenai(resp("oops", 5, 1), resp(OK, 6, 2))
    c, _ = client(fake)
    res = call(c)
    assert (res.usage.input_tokens, res.usage.output_tokens) == (11, 3)


def test_empty_response_is_a_schema_error():
    fake = FakeGenai(resp(None))
    c, _ = client(fake)
    with pytest.raises(LLMSchemaError):
        call(c)


def test_missing_key_fails_clearly_without_calling_anything():
    c = GeminiClient(Settings(_env_file=None))
    with pytest.raises(LLMConfigError) as e:
        call(c)
    assert "GEMINI_API_KEY" in str(e.value)


def test_api_key_never_appears_in_errors():
    secret = "AIzaSyA1234567890abcdefghijklmnopqrstuv12"
    fake = FakeGenai(api_error(403, "PERMISSION_DENIED", f"API key {secret} not valid"))
    c, _ = client(fake)
    with pytest.raises(LLMConfigError) as e:
        call(c)
    assert secret not in str(e.value)


@pytest.mark.parametrize("code,payload,cls", [
    (429, "rate limit exceeded, retry in 8s", LLMRateLimitError),
    (429, "Quota exceeded for metric ... PerDayPerProject", LLMQuotaError),
    (429, "check your plan and billing details", LLMQuotaError),
    (500, "x", LLMUnavailableError), (504, "x", LLMTimeoutError), (401, "x", LLMConfigError)])
def test_error_classification(code, payload, cls):
    assert classify_api_error(code, payload) is cls
