"""Memory endpoints, feedback and the audit record: ownership, isolation, deletion that really deletes, redaction."""
import json

import pytest

from api_helpers import DEMO_PASSWORD
from memory_helpers import extract, fact, mem_llm

VPN = "How do I connect to the VPN?"
EMP, EMP2 = "emp-sales", "emp-sales-2"


def seed(api, user, *facts):
    store = api.services.memory.store
    return [store.add(user, cat, text).memory.memory_id for cat, text in facts]


# ------------------------------------------------------------------------------------------------------ memory
def test_memory_list_is_only_the_callers(api):
    mine = seed(api, EMP, ("device_os", "Uses Windows 11"), ("device", "Has a Dell Latitude laptop"))
    theirs = seed(api, EMP2, ("device_os", "Uses macOS Sonoma"))
    body = api.client.get("/memory", headers=api.auth("emp")).json()
    assert body["count"] == 2 and [f["position"] for f in body["facts"]] == [1, 2]
    assert {f["id"] for f in body["facts"]} == set(mine) and theirs[0] not in {f["id"] for f in body["facts"]}
    assert "macOS" not in json.dumps(body)
    assert api.client.get("/memory", headers=api.auth("admin")).json() == {"count": 0, "facts": []}   # admins get no peek


def test_delete_own_fact_by_id_erases_it(api):
    (mid,) = seed(api, EMP, ("device_os", "Uses Windows 11 build 22631"))
    r = api.client.delete(f"/memory/{mid}", headers=api.auth("emp"))
    assert r.status_code == 200 and r.json() == {"deleted": 1}
    assert api.client.get("/memory", headers=api.auth("emp")).json()["count"] == 0
    assert "22631" not in api.db_dump()                                      # the text is gone from every table
    assert api.client.delete(f"/memory/{mid}", headers=api.auth("emp")).status_code == 404


def test_deleting_someone_elses_fact_is_404_and_changes_nothing(api):
    (theirs,) = seed(api, EMP2, ("device_os", "Uses macOS Sonoma 14.5"))
    for who in ("emp", "staff", "admin"):
        r = api.client.delete(f"/memory/{theirs}", headers=api.auth(who))
        assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    assert api.client.get("/memory", headers=api.auth("emp2")).json()["facts"][0]["text"].startswith("Uses macOS")
    assert api.client.delete("/memory/999999", headers=api.auth("emp")).status_code == 404       # same answer as "not yours"
    assert api.client.delete("/memory/abc", headers=api.auth("emp")).status_code == 422


def test_forget_by_phrase_deletes_only_the_matching_fact_of_the_caller(api):
    seed(api, EMP, ("device_os", "Uses Windows 11"), ("tools", "Works with the Outlook desktop app"))
    seed(api, EMP2, ("device_os", "Uses Windows 11"))                         # same words, other user: must survive
    r = api.client.post("/memory/forget", headers=api.auth("emp"), json={"phrase": "that I use Windows"})
    assert r.status_code == 200 and r.json()["deleted"] == 1 and "Windows" in r.json()["message"]
    mine = api.client.get("/memory", headers=api.auth("emp")).json()["facts"]
    assert [f["text"] for f in mine] == ["Works with the Outlook desktop app"]
    assert api.client.get("/memory", headers=api.auth("emp2")).json()["count"] == 1


def test_forget_phrase_without_a_match_deletes_nothing(api):
    seed(api, EMP, ("device_os", "Uses Windows 11"))
    r = api.client.post("/memory/forget", headers=api.auth("emp"), json={"phrase": "completely unrelated zebra topic"})
    assert r.status_code == 200 and r.json()["deleted"] == 0
    assert api.client.get("/memory", headers=api.auth("emp")).json()["count"] == 1


def test_forget_all_deletes_everything_of_the_caller_and_nothing_else(api):
    seed(api, EMP, ("device_os", "Uses Windows 11"), ("device", "Has a ThinkPad X1 Carbon"), ("tools", "Uses the Teams desktop app"))
    seed(api, EMP2, ("device_os", "Uses macOS Sonoma"))
    r = api.client.post("/memory/forget", headers=api.auth("emp"), json={"all": True})
    assert r.status_code == 200 and r.json()["deleted"] == 3
    assert api.client.get("/memory", headers=api.auth("emp")).json()["count"] == 0
    assert api.client.get("/memory", headers=api.auth("emp2")).json()["count"] == 1
    for text in ("Windows 11", "ThinkPad", "Teams desktop"):
        assert text not in api.db_dump()
    assert "macOS Sonoma" in api.db_dump()


@pytest.mark.parametrize("body", [{}, {"phrase": "x"}, {"phrase": "Windows", "all": True}, {"all": False}, {"phrase": "  "}])
def test_forget_needs_exactly_one_of_phrase_or_all(api, body):
    seed(api, EMP, ("device_os", "Uses Windows 11"))
    r = api.client.post("/memory/forget", headers=api.auth("emp"), json=body)
    assert r.status_code == 422
    assert api.client.get("/memory", headers=api.auth("emp")).json()["count"] == 1


def test_a_fact_learned_in_chat_is_visible_and_deletable_over_the_api(make_api):
    llm = mem_llm(memory_extract=[extract(fact("device_os", "Uses Windows 11", "I use Windows 11"))])
    w = make_api(llm)
    r = w.chat("emp", "I use Windows 11 and I cannot connect to the VPN. How do I connect to the VPN?")
    assert r.status_code == 200 and r.json()["memory"]["written"] == 1
    facts = w.client.get("/memory", headers=w.auth("emp")).json()["facts"]
    assert [f["text"] for f in facts] == ["Uses Windows 11"]
    assert w.client.get("/memory", headers=w.auth("emp2")).json()["count"] == 0
    assert w.client.delete(f"/memory/{facts[0]['id']}", headers=w.auth("emp")).json() == {"deleted": 1}
    assert "Windows 11" not in w.services.memory.store.history.__self__.conn.execute(
        "SELECT group_concat(coalesce(old_text,'') || coalesce(new_text,'')) FROM user_memory_history").fetchone()[0]


def test_memory_commands_in_chat_still_work_and_use_no_llm_call(api):
    seed(api, EMP, ("device_os", "Uses Windows 11"))
    r = api.chat("emp", "what do you remember about me")
    assert r.status_code == 200 and "Windows 11" in r.json()["answer"]
    assert r.json()["usage"]["llm_calls"] == 0
    r2 = api.chat("emp", "forget everything you know about me")
    assert r2.json()["memory"]["action"] == "forget_all"
    assert api.client.get("/memory", headers=api.auth("emp")).json()["count"] == 0


# ------------------------------------------------------------------------------------------------------ feedback
def test_feedback_on_own_answer_is_stored_and_can_be_changed(api):
    rid = api.chat("emp", VPN).json()["request_id"]
    r = api.client.post("/feedback", headers=api.auth("emp"), json={"request_id": rid, "rating": 1, "comment": "Worked, thanks"})
    assert r.status_code == 201
    body = r.json()
    assert body["rating"] == 1 and body["comment"] == "Worked, thanks" and body["updated"] is False and body["request_id"] == rid
    again = api.client.post("/feedback", headers=api.auth("emp"), json={"request_id": rid, "rating": -1})
    assert again.status_code == 201 and again.json()["id"] == body["id"] and again.json()["updated"] is True
    rows = api.services.conn.execute("SELECT user_id, rating, comment FROM feedback").fetchall()
    assert [(r["user_id"], r["rating"], r["comment"]) for r in rows] == [(EMP, -1, None)]


def test_feedback_for_someone_elses_or_an_unknown_request_is_the_same_404(api):
    rid = api.chat("emp", VPN).json()["request_id"]
    other = api.client.post("/feedback", headers=api.auth("emp2"), json={"request_id": rid, "rating": -1})
    unknown = api.client.post("/feedback", headers=api.auth("emp2"), json={"request_id": "0123456789abcdef", "rating": -1})
    admin = api.client.post("/feedback", headers=api.auth("admin"), json={"request_id": rid, "rating": 1})
    for r in (other, unknown, admin):
        assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    assert other.json()["error"]["message"] == unknown.json()["error"]["message"]
    assert api.services.conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 0


@pytest.mark.parametrize("body", [
    {"request_id": "r", "rating": 0}, {"request_id": "r", "rating": 2}, {"request_id": "r", "rating": "up"}, {"rating": 1},
    {"request_id": "", "rating": 1}, {"request_id": "r" * 41, "rating": 1}, {"request_id": "r", "rating": 1, "comment": "x" * 1001},
])
def test_invalid_feedback_is_422(api, body):
    assert api.client.post("/feedback", headers=api.auth("emp"), json=body).status_code == 422


def test_feedback_comment_is_redacted_before_storage_and_in_the_response(api):
    rid = api.chat("emp", VPN).json()["request_id"]
    r = api.client.post("/feedback", headers=api.auth("emp"), json={
        "request_id": rid, "rating": -1, "comment": f"Wrong. my password: {DEMO_PASSWORD}\x07\x00 please fix"})
    assert r.status_code == 201
    assert DEMO_PASSWORD not in r.text and "Tr0ub4dor" not in r.text and "\x07" not in r.json()["comment"]
    assert "Tr0ub4dor" not in api.db_dump() and "Tr0ub4dor" not in api.log.getvalue()
    assert "please fix" in r.json()["comment"]


def test_feedback_on_a_refused_request_is_allowed(api):
    rid = api.chat("emp", "What is the admin password for the VPN gateway?").json()["request_id"]
    assert api.client.post("/feedback", headers=api.auth("emp"), json={"request_id": rid, "rating": 1}).status_code == 201


# ------------------------------------------------------------------------------------------------------ audit
def test_owner_reads_the_audit_record_and_trace(api):
    rid = api.chat("emp", VPN).json()["request_id"]
    r = api.client.get(f"/audit/{rid}", headers=api.auth("emp"))
    assert r.status_code == 200
    body = r.json()
    assert body["request_id"] == rid and body["user_id"] == EMP and body["role"] == "employee" and body["outcome"] == "answered"
    assert body["llm_calls"] >= 3 and body["route"] and body["trace"] and body["error"] is None
    nodes = [e["node"] for e in body["trace"]]
    assert {"classify", "private_retrieve", "grade_private", "generate_answer"} <= set(nodes)
    assert "trace_json" not in body


def test_the_trace_names_chunks_but_holds_no_document_text(api):
    rid = api.chat("emp", VPN).json()["request_id"]
    text = api.client.get(f"/audit/{rid}", headers=api.auth("emp")).text
    assert "GlobalConnect" not in text and "Gateway unreachable" not in text           # sentences of vpn.txt
    assert "vpn.txt" in text                                                          # which document, not what it says


def test_only_the_owner_or_an_admin_can_read_an_audit_record(api):
    rid = api.chat("emp", VPN).json()["request_id"]
    missing = api.client.get("/audit/0123456789abcdef", headers=api.auth("emp2"))
    for who in ("emp2", "hr", "staff"):
        r = api.client.get(f"/audit/{rid}", headers=api.auth(who))
        assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
        assert r.json()["error"]["message"] == missing.json()["error"]["message"]         # indistinguishable from "no such id"
    assert api.client.get(f"/audit/{rid}", headers=api.auth("admin")).json()["user_id"] == EMP
    assert api.client.get("/audit/0123456789abcdef", headers=api.auth("admin")).status_code == 404


@pytest.mark.parametrize("rid", ["short", "0123456789ABCDEF", "0123456789abcdeg", "0123456789abcdef0", "..%2F..", "%27%20OR%201=1"])
def test_malformed_audit_ids_are_404(api, rid):
    assert api.client.get(f"/audit/{rid}", headers=api.auth("admin")).status_code == 404


def test_the_audit_record_of_a_question_with_a_secret_has_the_secret_removed(api):
    rid = api.chat("emp", f"Why does login fail? password={DEMO_PASSWORD}").json()["request_id"]
    r = api.client.get(f"/audit/{rid}", headers=api.auth("emp"))
    assert r.status_code == 200 and "Tr0ub4dor" not in r.text


def test_the_audit_endpoint_scrubs_on_the_way_out_even_if_the_row_was_not_clean(api):
    rid = api.chat("emp", VPN).json()["request_id"]
    api.services.conn.execute("UPDATE audit_log SET query_text = ?, trace_json = ? WHERE request_id = ?",
                              (f"password: {DEMO_PASSWORD}", json.dumps([{"node": "x", "summary": {"note": f"token={DEMO_PASSWORD}"}}]), rid))
    text = api.client.get(f"/audit/{rid}", headers=api.auth("emp")).text
    assert "Tr0ub4dor" not in text
