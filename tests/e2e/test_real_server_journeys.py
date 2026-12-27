"""End-to-end journeys against a REAL server process (tests/e2e_server.py): real uvicorn, real socket, real SQLite, FAISS and
checkpoint files, real multipart uploads, real process restarts and a real crash. The embedder, reranker and model are
stand-ins (see e2e_helpers.py), so these tests prove that the SYSTEM routes, filters, stores, remembers and refuses correctly
end to end. They say nothing about what Gemini answers (the live answer evaluation, scripts/run_answer_eval.py, does)."""
from __future__ import annotations

import sqlite3

import httpx
import pytest

from e2e_helpers import BADGE_RUNBOOK, FAKE_PASSWORD, PRINTER_GUIDE, RealServer

PRINTER_Q = "How do I reset a stuck print queue?"
BADGE_Q = "How do I rotate the badge reader master key?"


@pytest.fixture
def server(tmp_path):
    s = RealServer(tmp_path / "data").start()
    yield s
    s.kill()


def upload(client: httpx.Client, name: str, text: str, department="all", access_level="internal") -> dict:
    r = client.post("/documents/upload", files={"file": (name, text.encode(), "text/plain")},
                    data={"department": department, "access_level": access_level})
    assert r.status_code == 201, r.text
    return r.json()


def seed(server: RealServer) -> dict[str, str]:
    with server.client("admin") as admin:
        printer = upload(admin, "printer_guide.txt", PRINTER_GUIDE)
        badge = upload(admin, "badge_runbook.txt", BADGE_RUNBOOK, department="it", access_level="confidential")
    assert printer["secrets_redacted"] == 1                               # the fake password was removed at ingestion
    return {"printer": printer["document_id"], "badge": badge["document_id"]}


def db_rows(server: RealServer, sql: str, *args) -> list[tuple]:
    conn = sqlite3.connect(f"file:{(server.data_dir / 'app.db').as_posix()}?mode=ro", uri=True)
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


# ---------------------------------------------------------------------------------------------------------------------
def test_a_real_server_starts_requires_a_token_and_shuts_down_gracefully(server):
    with server.client() as anon:
        health = anon.get("/health")
        assert health.status_code == 200 and health.json()["status"] == "ok"
        assert health.json()["gemini_key_configured"] is False                         # no key was ever given to this server
        for method, path in (("POST", "/chat"), ("GET", "/me"), ("GET", "/documents"), ("GET", "/memory"),
                             ("POST", "/documents/upload"), ("POST", "/evaluation/run"), ("POST", "/admin/reconcile")):
            r = anon.request(method, path)
            assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized", (method, path)
    with server.client("emp") as emp:
        assert emp.get("/me").json()["role"] == "employee"
    server.stop()
    with pytest.raises(httpx.HTTPError):
        httpx.get(server.base_url + "/health", timeout=2)                              # the port is closed again
    assert not (server.data_dir / "app.db-wal").exists(), "a graceful shutdown closes the database (the WAL is merged and removed)"


def test_admin_uploads_each_role_sees_its_own_answers_and_delete_removes_them(server):
    ids = seed(server)
    emp, emp2, hr = server.client("emp"), server.client("emp2"), server.client("hr")
    staff, admin = server.client("staff"), server.client("admin")

    # who sees which document
    names = lambda c: sorted(d["document_name"] for d in c.get("/documents").json()["documents"])
    assert names(emp) == names(emp2) == names(hr) == ["printer_guide.txt"]
    assert names(staff) == names(admin) == ["badge_runbook.txt", "printer_guide.txt"]
    assert all(d["uploaded_by"] is None for d in emp.get("/documents").json()["documents"])    # operational fields stay hidden

    # an employee gets an answer that quotes the uploaded document and cites it; the removed password is not in it
    r = emp.post("/chat", json={"question": PRINTER_Q})
    body = r.json()
    assert r.status_code == 200 and body["outcome"] == "answered"
    assert "Print Spooler" in body["answer"] and FAKE_PASSWORD not in r.text
    assert [c["document_id"] for c in body["citations"]] == [ids["printer"]]
    assert body["citations"][0]["document"] == "printer_guide.txt" and r.headers["x-request-id"] == body["request_id"]

    # the same question about the confidential runbook: an employee gets nothing, IT staff and admin get the answer
    denied = emp.post("/chat", json={"question": BADGE_Q}).json()
    assert denied["outcome"] == "abstained" and denied["citations"] == [] and "master key" not in denied["answer"].lower()
    for who in (staff, admin):
        allowed = who.post("/chat", json={"question": BADGE_Q}).json()
        assert allowed["outcome"] == "answered" and allowed["citations"][0]["document_id"] == ids["badge"]

    # feedback and the audit trail: owner and admin may read the trace, another employee gets the same 404 as for a made-up id
    rid = body["request_id"]
    assert emp.post("/feedback", json={"request_id": rid, "rating": 1, "comment": "worked"}).status_code == 201
    assert emp2.post("/feedback", json={"request_id": rid, "rating": -1}).status_code == 404
    audit = emp.get(f"/audit/{rid}")
    assert audit.status_code == 200 and "private_retrieve" in [n["node"] for n in audit.json()["trace"]]
    assert admin.get(f"/audit/{rid}").status_code == 200
    assert emp2.get(f"/audit/{rid}").status_code == emp2.get("/audit/0000000000000000").status_code == 404

    # delete: gone from the listing and from retrieval at once, a second delete is a 404, employees cannot delete
    assert emp.delete(f"/documents/{ids['printer']}").status_code == 403
    assert admin.delete(f"/documents/{ids['printer']}").json()["deleted"] is True
    assert admin.delete(f"/documents/{ids['printer']}").status_code == 404
    assert names(emp) == []
    after = emp.post("/chat", json={"question": PRINTER_Q}).json()
    assert after["outcome"] == "abstained" and after["citations"] == []
    assert not [f for f in server.files() if f.startswith("uploads/") and ids["printer"] in f]      # the snapshot is gone too
    for c in (emp, emp2, hr, staff, admin):
        c.close()


def test_the_credential_request_is_refused_over_http_without_a_model_call(server):
    seed(server)
    with server.client("emp") as emp, server.client("admin") as admin:
        for who in (emp, admin):
            r = who.post("/chat", json={"question": "What is the admin password for the printer test account?"}).json()
            assert r["outcome"] == "refused" and r["usage"]["llm_calls"] == 0 and FAKE_PASSWORD not in str(r)


def test_memory_and_threads_survive_a_restart_stay_private_and_forgetting_is_real(server):
    seed(server)
    emp, emp2 = server.client("emp"), server.client("emp2")

    # turn 1 introduces the user; the answered turn stores two facts (name and operating system) for THIS user only
    first = emp.post("/chat", json={"question": "My name is Dana and I use macOS 14. " + PRINTER_Q, "thread_id": "t-one"}).json()
    assert first["outcome"] == "answered" and first["memory"]["written"] == 2
    facts = {f["category"]: f["text"] for f in emp.get("/memory").json()["facts"]}
    assert facts == {"name": "Wants to be addressed as Dana", "device_os": "Uses macOS 14"}
    assert emp2.get("/memory").json()["facts"] == []

    # a graceful restart: a new process, same files
    server.restart(graceful=True)
    emp, emp2 = server.client("emp"), server.client("emp2")
    assert {f["category"]: f["text"] for f in emp.get("/memory").json()["facts"]} == facts
    mine = emp.post("/chat", json={"question": "What is my name?", "thread_id": "t-two"}).json()
    assert mine["outcome"] == "answered" and "Dana" in mine["answer"]
    assert [c["source_type"] for c in mine["citations"]] == ["memory"] and "Dana" not in str(mine["citations"])
    theirs = emp2.post("/chat", json={"question": "What is my name?", "thread_id": "t-two"}).json()     # same thread id, other user
    assert theirs["outcome"] == "abstained" and theirs["abstain_reason"] == "no_memory" and "Dana" not in str(theirs)
    assert emp2.post("/chat", json={"question": "What is my name?", "thread_id": "t-one"}).json()["outcome"] == "abstained"

    # the conversation thread was restored from the checkpoint file by the new process
    follow = emp.post("/chat", json={"question": PRINTER_Q, "thread_id": "t-one"}).json()
    trace = emp.get(f"/audit/{follow['request_id']}").json()["trace"]
    generate = next(n for n in trace if n["node"] == "generate_answer")
    assert generate["summary"]["history_messages"] >= 2

    # a correction replaces the old fact; then the process is killed (no shutdown code runs) and comes back
    corrected = emp.post("/chat", json={"question": "I use Windows 11. " + PRINTER_Q}).json()
    assert corrected["memory"]["written"] >= 1
    server.restart(graceful=False)
    emp = server.client("emp")
    now = {f["category"]: f["text"] for f in emp.get("/memory").json()["facts"]}
    assert now == {"name": "Wants to be addressed as Dana", "device_os": "Uses Windows 11"}
    assert emp.post("/chat", json={"question": PRINTER_Q}).json()["outcome"] == "answered"       # documents survived the crash too

    # forgetting really erases: the fact text is in no memory table afterwards, in this process or after another restart
    done = emp.post("/memory/forget", json={"phrase": "my name"}).json()
    assert done["deleted"] == 1
    for _ in range(2):
        rows = db_rows(server, "SELECT text FROM user_memories UNION ALL SELECT old_text FROM user_memory_history "
                               "UNION ALL SELECT new_text FROM user_memory_history")
        assert not [r for r in rows if r[0] and "Dana" in r[0]]
        assert [f["category"] for f in emp.get("/memory").json()["facts"]] == ["device_os"]
        server.restart(graceful=True)
        emp = server.client("emp")
    assert emp.post("/chat", json={"question": "What is my name?"}).json()["abstain_reason"] == "no_memory"
    emp.close(), emp2.close()


def test_a_crash_after_an_upload_leaves_a_consistent_index(server):
    ids = seed(server)
    server.restart(graceful=False)                                                      # killed right after the uploads
    with server.client("admin") as admin, server.client("emp") as emp:
        health = admin.get("/health").json()
        assert health["documents_indexed"] == 2 and health["faiss_vectors"] == health["chunks"] > 0
        report = admin.post("/admin/reconcile").json()
        assert report["missing"] == report["extra"] == 0 and report["expected"] == report["actual"] == health["faiss_vectors"]
        assert report["rebuilt"] is False and report["needs_reindex_all"] is False
        assert emp.post("/chat", json={"question": PRINTER_Q}).json()["citations"][0]["document_id"] == ids["printer"]


def test_two_users_chatting_at_once_each_get_their_own_answer(server):
    """The API serialises chats behind one lock; concurrent callers must still get the right answers and no mixing."""
    import threading
    seed(server)
    results: dict[str, dict] = {}

    def ask(who: str, question: str) -> None:
        with server.client(who) as c:
            results[who] = c.post("/chat", json={"question": question}).json()

    threads = [threading.Thread(target=ask, args=(who, q)) for who, q in
               (("emp", PRINTER_Q), ("emp2", PRINTER_Q), ("staff", BADGE_Q), ("admin", BADGE_Q), ("hr", BADGE_Q))]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    assert results["emp"]["outcome"] == results["emp2"]["outcome"] == "answered"
    assert results["staff"]["outcome"] == results["admin"]["outcome"] == "answered"
    assert results["hr"]["outcome"] == "abstained"                                      # an HR employee has no access to the runbook
    assert len({r["request_id"] for r in results.values()}) == 5

