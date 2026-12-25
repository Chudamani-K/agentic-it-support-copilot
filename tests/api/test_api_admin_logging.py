"""Evaluation run, reconcile, and the logging policy (what is and is not written to the log)."""
import json
import logging

from api_helpers import DEMO_PASSWORD, TOKENS
from copilot.api.logging_config import RedactingFilter, configure_logging
from copilot.llm.gemini import LLMUnavailableError
from memory_helpers import mem_llm

VPN = "How do I connect to the VPN?"


# ------------------------------------------------------------------------------------------------------ evaluation
def test_evaluation_run_is_isolated_offline_and_writes_reports(api):
    docs_before = api.services.conn.execute("SELECT COUNT(*), SUM(chunk_count) FROM documents").fetchone()
    vectors_before = api.services.store.ntotal
    r = api.client.post("/evaluation/run", headers=api.auth("admin"), json={"modes": ["bm25", "hybrid"]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["kind"] == "retrieval" and body["n_questions"] > 10 and body["acl_leaks"] == 0
    assert set(body["modes"]) == {"bm25", "hybrid"}
    for mode in body["modes"].values():
        assert "overall" in mode and "latency_ms" in mode
    assert len(body["report_files"]) == 3 and all(f.endswith((".json", ".md", ".csv")) for f in body["report_files"])
    assert all(":" not in f and not f.startswith(("/", "\\")) for f in body["report_files"])   # never an absolute path
    reports = sorted(p.name for p in api.settings.eval_reports.iterdir())
    assert len(reports) == 3 and body["run_id"] in reports[0]
    assert api.llm.calls == []                                                               # no Gemini call
    docs_after = api.services.conn.execute("SELECT COUNT(*), SUM(chunk_count) FROM documents").fetchone()
    assert tuple(docs_before) == tuple(docs_after) and api.services.store.ntotal == vectors_before   # the live index untouched
    assert list(api.settings.eval_work.glob("*")) == []                                      # temporary work folder removed


def test_evaluation_defaults_to_all_four_modes_with_no_body(api):
    r = api.client.post("/evaluation/run", headers=api.auth("admin"))
    assert r.status_code == 200 and set(r.json()["modes"]) == {"dense", "bm25", "hybrid", "hybrid_rerank"}


def test_evaluation_rejects_unknown_modes_and_concurrent_runs(api):
    assert api.client.post("/evaluation/run", headers=api.auth("admin"), json={"modes": ["magic"]}).status_code == 422
    assert api.services.eval_lock.acquire(blocking=False)
    try:
        r = api.client.post("/evaluation/run", headers=api.auth("admin"), json={"modes": ["bm25"]})
        assert r.status_code == 409 and r.json()["error"]["code"] == "already_running"
    finally:
        api.services.eval_lock.release()


def test_evaluation_unavailable_without_a_runner(api):
    api.services.eval_runner = None
    assert api.client.post("/evaluation/run", headers=api.auth("admin")).status_code == 501


def test_evaluation_does_not_hold_the_chat_lock(api):
    """The run uses its own folder and connection, so a chat in the meantime is not blocked for its whole duration."""
    import threading
    started, finish = threading.Event(), threading.Event()
    real = api.services.eval_runner

    def slow(modes):
        started.set()
        finish.wait(5)
        return real(modes)

    api.services.eval_runner = slow
    result = {}
    t = threading.Thread(target=lambda: result.update(r=api.client.post("/evaluation/run", headers=api.auth("admin"),
                                                                         json={"modes": ["bm25"]})))
    t.start()
    assert started.wait(5)
    try:
        assert api.chat("emp", VPN).status_code == 200
    finally:
        finish.set()
        t.join(30)
    assert result["r"].status_code == 200


# ------------------------------------------------------------------------------------------------------ reconcile
def test_reconcile_reports_a_consistent_index(api):
    r = api.client.post("/admin/reconcile", headers=api.auth("admin"))
    assert r.status_code == 200
    body = r.json()
    assert body["expected"] == body["actual"] > 0 and body["missing"] == body["extra"] == 0
    assert body["added"] == body["removed"] == 0 and body["rebuilt"] is False and body["needs_reindex_all"] is False


def test_reconcile_repairs_a_vector_that_went_missing(api):
    ids = [r[0] for r in api.services.conn.execute("SELECT vector_id FROM chunk_vectors ORDER BY vector_id LIMIT 2")]
    before = api.services.store.ntotal
    api.services.store.remove(ids)
    assert api.services.store.ntotal == before - len(ids)
    body = api.client.post("/admin/reconcile", headers=api.auth("admin")).json()
    assert body["missing"] == len(ids) and body["added"] == len(ids)
    assert api.services.store.ntotal == before


# ------------------------------------------------------------------------------------------------------ logging policy
def events(api):
    return [json.loads(line) for line in api.log.getvalue().splitlines() if line.startswith("{")]


def test_every_request_is_one_json_line_with_the_policy_fields_and_nothing_more(api):
    api.client.get("/me", headers=api.auth("staff"))
    ev = [e for e in events(api) if e["event"] == "request"]
    assert len(ev) == 1
    e = ev[0]
    assert {"ts", "level", "logger", "event", "request_id", "method", "path", "status", "duration_ms", "user", "role"} <= set(e)
    assert (e["method"], e["path"], e["status"], e["user"], e["role"]) == ("GET", "/me", 200, "staff-it", "it_staff")
    assert isinstance(e["duration_ms"], int)


def test_query_strings_headers_and_bodies_are_never_logged(api):
    marker = "QUERYSTRING-MARKER-8812"
    api.client.get(f"/documents?include_all=false&x={marker}", headers={**api.auth("emp"), "X-Custom": "HEADER-MARKER-1"})
    api.client.post("/chat", headers=api.auth("emp"), json={"question": f"{VPN} BODY-MARKER-9921"})
    api.client.post("/feedback", headers=api.auth("emp"), json={"request_id": "0123456789abcdef", "rating": 1, "comment": "COMMENT-MARKER-3"})
    log = api.log.getvalue()
    for m in (marker, "HEADER-MARKER", "BODY-MARKER", "COMMENT-MARKER", "How do I connect"):
        assert m not in log
    assert any(e.get("path") == "/documents" for e in events(api))


def test_failed_and_unknown_requests_are_logged_with_their_status(api):
    api.client.get("/nope")
    api.client.get("/me")
    statuses = {(e["path"], e["status"]) for e in events(api) if e["event"] == "request"}
    assert ("/nope", 404) in statuses and ("/me", 401) in statuses


def test_the_redacting_filter_masks_secrets_and_tokens_in_any_log_record(tmp_path):
    import io
    buf = io.StringIO()
    configure_logging("DEBUG", stream=buf)
    logging.getLogger("copilot.test").warning(
        "oops password: %s and header Authorization: Bearer %s and itc_%s", DEMO_PASSWORD, TOKENS["admin"], "X" * 40)
    out = buf.getvalue()
    assert "Tr0ub4dor" not in out and TOKENS["admin"] not in out and "XXXXXXXXXXXX" not in out
    assert "oops" in out
    assert RedactingFilter().filter(logging.LogRecord("n", 20, "p", 1, "fine message", None, None)) is True


def test_an_exception_is_logged_by_type_without_message_or_traceback(api, monkeypatch):
    def boom(*a, **kw):
        raise ValueError(f"the question contained {DEMO_PASSWORD}")
    monkeypatch.setattr(api.services.agent, "ask", boom)
    assert api.chat("emp", VPN).status_code == 500
    log = api.log.getvalue()
    assert "ValueError" in log and "Tr0ub4dor" not in log and "Traceback" not in log


def test_a_model_failure_is_logged_without_the_provider_text(make_api):
    w = make_api(mem_llm(classify=[LLMUnavailableError("PROVIDER-RAW-TEXT internal-host.example")]))
    assert w.chat("emp", VPN).status_code == 503
    assert "PROVIDER-RAW-TEXT" not in w.log.getvalue()


def test_the_secret_sweep_a_password_used_everywhere_ends_up_nowhere(api):
    """One fake credential sent through every endpoint that accepts free text. It may be echoed to nobody, stored nowhere
    (database, vector index, snapshots, token file) and never logged."""
    responses = []
    responses.append(api.chat("emp", f"Why does login fail? password: {DEMO_PASSWORD}"))
    responses.append(api.chat("emp", f"My token is {DEMO_PASSWORD}, what is the admin password for the VPN gateway?"))
    up = api.upload("admin", "sweep.txt", f"Notes\nthe service password: {DEMO_PASSWORD}\nPrinter queue restart steps.\n".encode() * 8)
    responses.append(up)
    rid = responses[0].json()["request_id"]
    responses.append(api.client.post("/feedback", headers=api.auth("emp"), json={"request_id": rid, "rating": -1,
                                                                                  "comment": f"password={DEMO_PASSWORD}"}))
    responses.append(api.client.post("/memory/forget", headers=api.auth("emp"), json={"phrase": f"password {DEMO_PASSWORD}"}))
    responses.append(api.client.get(f"/audit/{rid}", headers=api.auth("emp")))
    responses.append(api.client.get("/documents", headers=api.auth("admin")))
    for r in responses:
        assert "Tr0ub4dor" not in r.text and DEMO_PASSWORD not in r.text
    assert "Tr0ub4dor" not in api.db_dump()
    assert b"Tr0ub4dor" not in api.disk_dump()
    assert "Tr0ub4dor" not in api.log.getvalue()
