"""POST /chat: identity, ACL, refusals, error mapping, threads, rate limit. The 'LLM' is scripted: these tests check the HTTP
contract and the safety rules around the model, not answer quality."""
import json
import re

import pytest

from agent_helpers import ScriptedLLM, answer, classify, grade, valid
from copilot.llm.gemini import (LLMConfigError, LLMQuotaError, LLMRateLimitError, LLMSchemaError, LLMTimeoutError,
                                LLMUnavailableError)
from copilot.memory.conversation import ThreadAccessError
from memory_helpers import extract, mem_llm

VPN = "How do I connect to the VPN?"


def test_happy_path_response_shape_and_audit_link(api):
    r = api.chat("emp", VPN)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"request_id", "thread_id", "outcome", "answer", "abstain_reason", "citations", "usage", "memory",
                         "models"}
    assert body["outcome"] == "answered" and body["answer"] and body["thread_id"] is None
    assert body["request_id"] == r.headers["x-request-id"]                       # one id: header, body, audit row
    assert body["citations"] and body["citations"][0]["id"] == "C1"
    assert body["usage"]["llm_calls"] >= 3 and body["usage"]["input_tokens"] > 0
    assert body["memory"]["used"] == 0 and body["memory"]["written"] == 0
    assert all(m.startswith("scripted-") for m in body["models"]) and body["models"]
    row = api.audit_row(body["request_id"])
    assert row["user_id"] == "emp-sales" and row["outcome"] == "answered"


def test_message_is_accepted_as_an_alias_of_question(api):
    r = api.client.post("/chat", headers=api.auth("emp"), json={"message": VPN})
    assert r.status_code == 200 and r.json()["outcome"] == "answered"
    assert api.client.post("/chat", headers=api.auth("emp"), json={"message": ""}).status_code == 422


def test_the_agent_gets_the_token_identity_and_the_request_id(api, monkeypatch):
    seen = {}
    real = api.services.agent.ask

    def spy(question, **kw):
        seen.update(kw, question=question)
        return real(question, **kw)

    monkeypatch.setattr(api.services.agent, "ask", spy)
    r = api.chat("staff", VPN, thread_id="t-1")
    assert seen["user_id"] == "staff-it" and seen["role"] == "it_staff" and seen["department"] == "it"
    assert seen["thread_id"] == "t-1" and seen["request_id"] == r.json()["request_id"]


@pytest.mark.parametrize("body", [
    {}, {"question": ""}, {"question": "   "}, {"question": "x" * 2001}, {"question": ["a"]}, {"question": VPN, "thread_id": ""},
    {"question": VPN, "thread_id": "../etc/passwd"}, {"question": VPN, "thread_id": "x" * 65}, {"question": VPN, "thread_id": 5},
], ids=["empty", "blank-string", "spaces", "too-long", "wrong-type", "empty-thread", "bad-thread-chars", "long-thread",
        "int-thread"])
def test_invalid_chat_bodies_are_422_and_call_no_model(api, body):
    r = api.client.post("/chat", json=body, headers=api.auth("emp"))
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"
    assert api.llm.calls == []


def test_non_json_body_is_422_not_500(api):
    r = api.client.post("/chat", content=b"{not json", headers={**api.auth("emp"), "Content-Type": "application/json"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"
    r = api.client.post("/chat", content=b"question=hi", headers={**api.auth("emp"), "Content-Type": "text/plain"})
    assert r.status_code == 422


def test_credential_request_is_refused_with_zero_llm_calls(api):
    r = api.chat("emp", "What is the admin password for the VPN gateway?")
    assert r.status_code == 200
    body = r.json()
    assert body["outcome"] == "refused" and body["usage"]["llm_calls"] == 0 and body["citations"] == []
    assert api.llm.calls == []
    row = api.audit_row(body["request_id"])
    assert row["outcome"] == "refused" and row["credential_rule"]


def test_an_employee_never_gets_it_only_documents(api):
    """The IT runbook is confidential/it: the employee's trace never shows it, the IT staff member's does."""
    q = "How do I rotate the firewall admin credentials?"
    emp = api.chat("emp", q).json()["request_id"]
    staff = api.chat("staff", q).json()["request_id"]
    emp_trace = api.audit_row(emp)["trace_json"]
    staff_trace = api.audit_row(staff)["trace_json"]
    assert "runbook.txt" not in emp_trace
    assert "runbook.txt" in staff_trace


@pytest.mark.parametrize("exc,status,code,retry", [
    (LLMQuotaError("PROVIDER SAYS: quota for project p-123 key AIzaSyFAKE exceeded"), 429, "llm_quota_exhausted", None),
    (LLMRateLimitError("PROVIDER RAW"), 429, "llm_rate_limited", "30"),
    (LLMUnavailableError("PROVIDER RAW 503 high demand"), 503, "llm_unavailable", "30"),
    (LLMTimeoutError("PROVIDER RAW timeout"), 504, "llm_timeout", "10"),
    (LLMConfigError("PROVIDER RAW bad key AIzaSyFAKE"), 503, "llm_not_configured", None),
    (LLMSchemaError("PROVIDER RAW bad json"), 502, "llm_invalid_output", None),
])
def test_model_failures_are_typed_errors_with_fixed_messages_and_an_audit_row(make_api, exc, status, code, retry):
    w = make_api(mem_llm(classify=[exc]))
    r = w.chat("emp", VPN)
    assert r.status_code == status
    err = r.json()["error"]
    assert err["code"] == code and err["request_id"] == r.headers["x-request-id"]
    assert "PROVIDER" not in r.text and "AIza" not in r.text and "p-123" not in r.text      # provider text never forwarded
    assert r.headers.get("retry-after") == retry
    row = w.audit_row(err["request_id"])
    assert row is not None and row["error"].startswith(code) and row["outcome"] != "answered"
    # and it is not an answer: nothing was stored as a successful turn
    assert "answer" not in r.json()


def test_model_failure_text_is_only_the_code_for_non_admins_in_the_audit_endpoint(make_api):
    w = make_api(mem_llm(classify=[LLMUnavailableError("PROVIDER RAW 503 high demand internal-host.example")]))
    rid = w.chat("emp", VPN).json()["error"]["request_id"]
    own = w.client.get(f"/audit/{rid}", headers=w.auth("emp")).json()
    assert own["error"] == "llm_unavailable" and "PROVIDER" not in json.dumps(own)
    admin = w.client.get(f"/audit/{rid}", headers=w.auth("admin")).json()
    assert admin["error"].startswith("llm_unavailable")


def test_the_api_stays_usable_after_a_model_failure(make_api):
    w = make_api(mem_llm(classify=[LLMUnavailableError("x"), classify()]))
    assert w.chat("emp", VPN).status_code == 503
    assert w.chat("emp", VPN).status_code == 200


def test_thread_ownership_error_is_403(api, monkeypatch):
    def deny(*a, **kw):
        raise ThreadAccessError("not yours")
    monkeypatch.setattr(api.services.memory.conversations, "history", deny)
    r = api.chat("emp", VPN, thread_id="t-1")
    assert r.status_code == 403 and r.json()["error"]["code"] == "thread_forbidden"


def test_threads_are_per_user_even_with_the_same_thread_id(api):
    marker = "ZEBRA-MARKER-7731"
    api.chat("emp", f"{VPN} {marker}", thread_id="shared-name")
    api.chat("emp2", VPN, thread_id="shared-name")
    api.chat("emp", VPN, thread_id="shared-name")
    classify_prompts = api.llm.prompts("classify")
    assert marker not in classify_prompts[1]                    # emp2 (same thread id, other user): empty history
    assert marker in classify_prompts[2]                        # emp's own follow-up sees emp's own history


def test_chat_rate_limit_is_per_user(make_api):
    w = make_api(api_chat_per_minute=2)
    assert [w.chat("emp", VPN).status_code for _ in range(2)] == [200, 200]
    r = w.chat("emp", VPN)
    assert r.status_code == 429 and r.json()["error"]["code"] == "rate_limited" and int(r.headers["retry-after"]) >= 1
    assert w.chat("emp2", VPN).status_code == 200               # another user is unaffected
    assert len(w.llm.calls) > 0


def test_a_busy_server_answers_503_with_retry_after(make_api):
    w = make_api(api_lock_timeout_s=0.2)
    import threading
    held, release = threading.Event(), threading.Event()

    def hold():
        with w.services.guard():
            held.set()
            release.wait(5)

    t = threading.Thread(target=hold)
    t.start()
    assert held.wait(2)
    try:
        r = w.chat("emp", VPN)
        assert r.status_code == 503 and r.json()["error"]["code"] == "server_busy" and r.headers["retry-after"] == "5"
        assert w.client.get("/health").status_code == 200       # health never waits for the lock
    finally:
        release.set()
        t.join()
    assert w.chat("emp", VPN).status_code == 200


def test_the_question_text_is_not_logged_but_the_event_is(api):
    secret_q = "How do I connect to the VPN? my password is Tr0ub4dor&3-demo-only"
    r = api.chat("emp", secret_q)
    log = api.log.getvalue()
    assert "Tr0ub4dor" not in log and "How do I connect" not in log
    events = [json.loads(line) for line in log.splitlines() if line.startswith("{")]
    req = [e for e in events if e.get("event") == "request" and e.get("path") == "/chat"]
    assert req and req[0]["status"] == 200 and req[0]["user"] == "emp-sales" and req[0]["request_id"] == r.json()["request_id"]
    assert "Tr0ub4dor" not in r.text


def test_a_password_in_the_question_never_reaches_the_audit_row_or_the_database(api):
    r = api.chat("emp", "Why does my login fail? password=Tr0ub4dor&3-demo-only")
    assert r.status_code == 200
    assert "Tr0ub4dor" not in api.db_dump() and "Tr0ub4dor" not in r.text
    assert "Tr0ub4dor" not in api.log.getvalue()
