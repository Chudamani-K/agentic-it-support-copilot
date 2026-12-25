"""/health, the error shape, request ids, body limits, CORS, version."""
import re
import tomllib
from pathlib import Path

import pytest

import copilot
from api_helpers import ApiWorld, TOKENS
from copilot.api.app import create_app
from copilot.api.identity import DemoUsers
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]


def test_version_matches_pyproject():
    assert tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"] == copilot.__version__


def test_health_needs_no_token_and_reports_state(api):
    r = api.client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["db_ok"] is True and body["memory_enabled"] is True
    assert body["version"] == copilot.__version__ and body["auth_mode"] == "demo-bearer-token"
    assert body["schema_version"] == 5 and body["documents_indexed"] == 5 and body["chunks"] >= 5
    assert body["faiss_vectors"] == body["chunks"]
    assert body["gemini_key_configured"] is False and body["tavily_key_configured"] is False


def test_health_holds_no_secret_even_when_keys_are_configured(make_api):
    w = make_api(gemini_api_key="AIza-fake-gemini-key-0123456789abcdef", tavily_api_key="tvly-fake-tavily-key-9876543210")
    r = w.client.get("/health")
    text = r.text + str(dict(r.headers))
    assert r.json()["gemini_key_configured"] is True and r.json()["tavily_key_configured"] is True
    assert "AIza" not in text and "tvly" not in text and "fake-gemini" not in text and "fake-tavily" not in text
    assert all(t not in text for t in TOKENS.values())
    assert set(r.json()) == {"status", "version", "auth_mode", "db_ok", "schema_version", "documents_indexed", "chunks",
                             "faiss_vectors", "memory_enabled", "gemini_key_configured", "tavily_key_configured"}
    assert all(isinstance(v, (bool, int, str, type(None))) for v in r.json().values())


def test_health_answers_while_the_worker_lock_is_held(api):
    assert api.services.lock.acquire(timeout=1)
    try:
        assert api.client.get("/health").status_code == 200
    finally:
        api.services.lock.release()


def test_health_is_degraded_before_the_services_exist(tmp_path):
    w = ApiWorld(tmp_path / "x", load_corpus=False)
    app = create_app(w.settings, users=DemoUsers([{"user_id": "u", "role": "admin", "department": "it", "token": "t" * 30}]))
    r = TestClient(app).get("/health")                       # lifespan not started: no services yet
    assert r.status_code == 200 and r.json()["status"] == "degraded" and r.json()["faiss_vectors"] is None
    assert TestClient(app).post("/chat", json={"question": "hi"}, headers={"Authorization": "Bearer " + "t" * 30}).status_code == 503
    w.close()


def test_every_response_has_a_server_made_request_id(api):
    r = api.client.get("/health", headers={"X-Request-ID": "deadbeefdeadbeef"})
    rid = r.headers["x-request-id"]
    assert re.fullmatch(r"[0-9a-f]{16}", rid) and rid != "deadbeefdeadbeef"           # the client cannot choose it
    assert api.client.get("/health").headers["x-request-id"] != rid


def test_security_headers(api):
    r = api.client.get("/health")
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("method,path,status,code", [
    ("GET", "/nope", 404, "not_found"),
    ("PUT", "/health", 405, "method_not_allowed"),
    ("GET", "/chat", 405, "method_not_allowed"),
])
def test_error_shape_for_routing_errors(api, method, path, status, code):
    r = api.client.request(method, path)
    assert r.status_code == status
    err = r.json()["error"]
    assert err["code"] == code and err["request_id"] == r.headers["x-request-id"] and err["message"]
    assert set(err) <= {"code", "message", "request_id", "details"}


def test_validation_errors_name_the_problem_but_never_echo_the_input(api):
    secret = "password=Hunter2-Not-Real-Value-123"
    r = api.client.post("/chat", headers=api.auth("emp"), json={"question": 12345, "thread_id": secret})
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "validation_error" and err["request_id"] == r.headers["x-request-id"]
    assert {d["field"] for d in err["details"]} >= {"question", "thread_id"}
    assert "Hunter2" not in r.text and "12345" not in r.text


def test_an_unhandled_bug_is_a_generic_500_with_a_request_id_and_nothing_else(api, monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("secret internal detail: password=Hunter2-Not-Real-Value-123 at C:\\internal\\path")
    monkeypatch.setattr(api.services.agent, "ask", boom)
    r = api.chat("emp", "How do I connect to the VPN?")
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "internal_error" and r.json()["error"]["request_id"] == r.headers["x-request-id"]
    assert "secret internal" not in r.text and "Hunter2" not in r.text and "internal\\path" not in r.text
    log = api.log.getvalue()
    assert "unhandled_error" in log and "RuntimeError" in log and "Hunter2" not in log and "secret internal" not in log


def test_json_bodies_over_the_limit_are_refused_before_parsing(api):
    big = {"question": "x" * 70_000}
    r = api.client.post("/chat", headers=api.auth("emp"), json=big)
    assert r.status_code == 413 and r.json()["error"]["code"] == "payload_too_large"


def test_a_chunked_body_without_a_content_length_is_limited_too(api):
    def chunks():
        for _ in range(80):
            yield b"x" * 1024
    r = api.client.post("/chat", headers={**api.auth("emp"), "Content-Type": "application/json"}, content=chunks())
    assert r.status_code == 413 and r.json()["error"]["code"] == "payload_too_large"


def test_cors_is_off_by_default(api):
    r = api.client.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in r.headers
    pre = api.client.options("/chat", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in pre.headers


def test_cors_allows_only_the_configured_origin(make_api):
    w = make_api(api_cors_origins=("http://localhost:8501",))
    ok = w.client.get("/health", headers={"Origin": "http://localhost:8501"})
    bad = w.client.get("/health", headers={"Origin": "http://evil.example"})
    assert ok.headers["access-control-allow-origin"] == "http://localhost:8501"
    assert "access-control-allow-origin" not in bad.headers
    assert "access-control-allow-credentials" not in ok.headers


def test_docs_can_be_switched_off(make_api):
    assert make_api(api_docs_enabled=False).client.get("/openapi.json").status_code == 404
    assert make_api().client.get("/openapi.json").status_code == 200


def test_migration_5_creates_the_feedback_table(api):
    cols = {r["name"] for r in api.services.conn.execute("PRAGMA table_info(feedback)")}
    assert cols == {"id", "request_id", "user_id", "rating", "comment", "created_at", "updated_at"}
    idx = {r["name"] for r in api.services.conn.execute("PRAGMA index_list(feedback)")}
    assert "uq_feedback_user_request" in idx
