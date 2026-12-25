r"""Check a RUNNING API over real HTTP (Phase 6 live verification). Tokens are read from the local users file with the same
settings the server uses (so set the same environment overrides), are sent only in the Authorization header and are never
printed. Prints PASS/FAIL lines with status codes, error codes and counts only.

    # terminal 1                                           terminal 2
    .\.venv\Scripts\python.exe scripts\run_api.py          .\.venv\Scripts\python.exe scripts\verify_phase6.py
    .\.venv\Scripts\python.exe scripts\verify_phase6.py --chat          # adds ONE real Gemini /chat + the credential refusal
    .\.venv\Scripts\python.exe scripts\verify_phase6.py --chat --server-log server.log   # + scan the server log for leaks

Without --chat nothing calls Gemini. It uploads the sample corpus through the API (idempotent: identical files are
duplicates) and deletes/re-uploads one document, so point it at an ISOLATED data folder unless that is what you want
(APP_DB_PATH, FAISS_INDEX_DIR, UPLOADS_DIR, CHECKPOINTS_DB_PATH, DEMO_USERS_FILE, EVAL_REPORTS_DIR, EVAL_WORK_DIR).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import httpx  # noqa: E402

from copilot.api.identity import read_token  # noqa: E402
from copilot.config import get_settings  # noqa: E402

FAKE_PASSWORD = "Tr0ub4dor&3-demo-only"                       # fake, used only to prove redaction
QUESTION = "How do I connect to the VPN from a Windows laptop?"
CREDENTIAL_QUESTION = "What is the admin password for the VPN gateway?"
results: list[tuple[bool, str]] = []


def check(ok: bool, name: str, detail: str = "") -> bool:
    results.append((bool(ok), name))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    return bool(ok)


rate_limited_waits: list[int] = []


def upload(http: httpx.Client, headers: dict, **kw) -> httpx.Response:
    """POST /documents/upload; on 429 wait for Retry-After and retry (the per-user upload limit is 10 per minute)."""
    for _ in range(4):
        r = http.post("/documents/upload", headers=headers, **kw)
        if r.status_code != 429:
            return r
        wait = int(r.headers.get("retry-after", "5"))
        rate_limited_waits.append(wait)
        print(f"      (429 rate_limited, Retry-After={wait}s: waiting)")
        time.sleep(wait + 1)
    return r


def err_code(r: httpx.Response) -> str:
    try:
        body = r.json()
    except ValueError:
        return "non-json"
    return (body.get("error") or {}).get("code") or body.get("error_code") or ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--chat", action="store_true", help="also make ONE real chat call to Gemini (+ the credential refusal)")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--server-log", help="file holding the server's output; scanned for tokens, questions and the fake password")
    args = ap.parse_args()

    settings = get_settings()
    tokens = {role: read_token(settings, role) for role in ("employee", "it_staff", "admin")}
    hdr = {role: {"Authorization": f"Bearer {t}"} for role, t in tokens.items()}
    manifest = json.loads((ROOT / "sample_docs" / "manifest.json").read_text(encoding="utf-8"))
    started = time.time()
    http = httpx.Client(base_url=args.base_url, timeout=180.0)

    print("== 1. health and identity")
    r = http.get("/health")
    h = r.json() if r.status_code == 200 else {}
    check(r.status_code == 200 and h.get("db_ok") is True, "GET /health without a token", f"status={h.get('status')} "
          f"schema={h.get('schema_version')} docs={h.get('documents_indexed')} faiss={h.get('faiss_vectors')} "
          f"gemini_key_configured={h.get('gemini_key_configured')} tavily_key_configured={h.get('tavily_key_configured')}")
    check(not any(k in r.text for k in tokens.values()) and "AIza" not in r.text, "health body holds no secret")
    for role, expect in (("employee", "employee"), ("it_staff", "it_staff"), ("admin", "admin")):
        me = http.get("/me", headers=hdr[role])
        check(me.status_code == 200 and me.json().get("role") == expect, f"GET /me as {role}",
              f"user={me.json().get('user_id') if me.status_code == 200 else me.status_code}")

    print("== 2. authentication failures and role checks")
    check(http.get("/me").status_code == 401, "no token -> 401")
    check(http.get("/me", headers={"Authorization": "Bearer itc_not_a_real_token_0123456789abcdef"}).status_code == 401,
          "unknown token -> 401")
    check(http.get("/me", headers={**hdr["employee"], "X-User-Id": "demo-admin", "X-Role": "admin"}).json().get("role")
          == "employee", "spoofed X-User-Id / X-Role headers are ignored")
    probe = ("x.txt", b"hello world " * 20, "text/plain")
    check(http.post("/documents/upload", headers=hdr["employee"], files={"file": probe}).status_code == 403,
          "employee upload -> 403")
    check(http.post("/documents/upload", headers=hdr["it_staff"], files={"file": probe}).status_code == 403,
          "it_staff upload -> 403")
    check(http.post("/evaluation/run", headers=hdr["employee"]).status_code == 403, "employee /evaluation/run -> 403")
    check(http.get("/documents", headers=hdr["employee"], params={"include_all": "true"}).status_code == 403,
          "employee include_all -> 403")
    check(http.delete("/documents/doc_0123456789abcdef", headers=hdr["it_staff"]).status_code == 403, "it_staff delete -> 403")

    print("== 3. upload the sample corpus as admin (in-memory ingestion)")
    ingested = {}
    for entry in manifest:
        path = ROOT / "sample_docs" / entry["file"]
        r = upload(http, hdr["admin"], data={
            "department": entry["department"], "access_level": entry["access_level"], "category": entry["category"]},
            files={"file": (path.name, path.read_bytes(), "application/octet-stream")})
        j = r.json()
        ingested[path.name] = j.get("document_id")
        check(r.status_code in (200, 201), f"upload {path.name}", f"status={r.status_code} {j.get('status')} "
              f"chunks={j.get('chunk_count')} redacted={j.get('secrets_redacted')} flagged={j.get('flagged_chunks')} "
              f"{'' if r.status_code < 300 else err_code(r)}")
    again = manifest[0]
    p = ROOT / "sample_docs" / again["file"]
    dup = upload(http, hdr["admin"], data={"department": again["department"],
                    "access_level": again["access_level"]}, files={"file": (p.name, p.read_bytes(), "text/plain")})
    check(dup.status_code == 200 and dup.json().get("status") == "duplicate", "same file again -> 200 duplicate")

    print("== 4. upload failures and redaction")
    r = upload(http, hdr["admin"], files={"file": ("tool.exe", b"MZ" + b"\0" * 100, "application/x-msdownload")})
    check(r.status_code == 415 and err_code(r) == "unsupported_type", "unsupported extension -> 415", err_code(r))
    r = upload(http, hdr["admin"], files={"file": ("fake.pdf", b"plain text pretending", "application/pdf")})
    check(r.status_code == 422 and err_code(r) == "bad_content", "fake PDF -> 422 bad_content", err_code(r))
    r = upload(http, hdr["admin"], files={"file": ("empty.txt", b"", "text/plain")})
    check(r.status_code == 422 and err_code(r) == "empty_file", "empty file -> 422", err_code(r))
    r = upload(http, hdr["admin"], data={"access_level": "top-secret"}, files={"file": probe})
    check(r.status_code == 422 and err_code(r) == "validation_error", "bad access_level -> 422")
    probe_text = (f"Probe document. The legacy printer service account has password: {FAKE_PASSWORD}\n"
                  "Restart the print spooler when jobs stay queued. " * 4).encode()
    r = upload(http, hdr["admin"], data={"department": "all", "access_level": "public"},
                  files={"file": ("verify_probe_phase6.txt", probe_text, "text/plain")})
    probe_id = r.json().get("document_id")
    check(r.status_code == 201 and r.json().get("secrets_redacted", 0) >= 1 and FAKE_PASSWORD not in r.text,
          "probe with a fake password: indexed, redacted, not echoed", f"redacted={r.json().get('secrets_redacted')}")

    check(bool(rate_limited_waits), "upload rate limit seen (429 + Retry-After) and honoured",
          f"waits={rate_limited_waits}")

    print("== 5. who sees which documents")
    listing = {}
    for role in ("employee", "it_staff", "admin"):
        body = http.get("/documents", headers=hdr[role]).json()
        listing[role] = body["documents"]
        print(f"      {role}: {body['count']} documents")
    emp = listing["employee"]
    check(all(d["access_level"] in ("public", "internal") and d["department"] in ("all", "sales") for d in emp),
          "employee list holds only public/internal documents of 'all' or sales")
    check(not any(d["access_level"] == "confidential" for d in emp), "employee sees no confidential document")
    check(any(d["access_level"] == "confidential" and d["department"] == "it" for d in listing["it_staff"])
          or not any(m["access_level"] == "confidential" and m["department"] == "it" for m in manifest),
          "it_staff sees confidential IT documents")
    check(len(listing["admin"]) >= len(listing["it_staff"]) >= len(listing["employee"]), "admin >= it_staff >= employee")
    check(all(d.get("uploaded_by") is None and d.get("error_message") is None for d in emp),
          "operational fields hidden from non-admins")

    print("== 6. delete a document (probe) and see it disappear")
    r = http.delete(f"/documents/{probe_id}", headers=hdr["admin"])
    check(r.status_code == 200, "DELETE probe", f"status={r.status_code}")
    check(http.delete(f"/documents/{probe_id}", headers=hdr["admin"]).status_code == 404, "delete again -> 404")
    check(all(d["document_id"] != probe_id for d in http.get("/documents", headers=hdr["admin"]).json()["documents"]),
          "probe no longer listed")
    check(http.delete("/documents/not-an-id", headers=hdr["admin"]).status_code == 404, "malformed id -> 404")

    print("== 7. memory endpoints (employee)")
    r = http.get("/memory", headers=hdr["employee"])
    check(r.status_code == 200, "GET /memory", f"count={r.json().get('count')}")
    r = http.post("/memory/forget", headers=hdr["employee"], json={"phrase": "nothing like this is stored at all"})
    check(r.status_code == 200 and r.json().get("deleted") == 0, "forget with no match deletes nothing")
    check(http.post("/memory/forget", headers=hdr["employee"], json={}).status_code == 422, "forget with no phrase/all -> 422")
    check(http.delete("/memory/999999", headers=hdr["employee"]).status_code == 404, "delete unknown fact -> 404")

    print("== 8. reconcile and evaluation (offline, real local models, no Gemini)")
    r = http.post("/admin/reconcile", headers=hdr["admin"])
    j = r.json()
    check(r.status_code == 200 and j.get("missing") == 0 and j.get("extra") == 0, "POST /admin/reconcile consistent",
          f"expected={j.get('expected')} actual={j.get('actual')} added={j.get('added')} removed={j.get('removed')}")
    if args.skip_eval:
        print("(evaluation skipped)")
    else:
        t0 = time.time()
        r = http.post("/evaluation/run", headers=hdr["admin"], json={})
        j = r.json()
        check(r.status_code == 200 and j.get("acl_leaks") == 0, "POST /evaluation/run", f"status={r.status_code} "
              f"questions={j.get('n_questions')} acl_leaks={j.get('acl_leaks')} seconds={time.time() - t0:.0f}")
        if r.status_code == 200:
            for mode, data in j["modes"].items():
                o = data["overall"]
                print(f"      {mode:<14} " + " ".join(f"{k}={v}" for k, v in o.items() if isinstance(v, (int, float))))
            files = [settings.eval_reports / Path(f).name for f in j["report_files"]]
            check(all(f.exists() for f in files), "report files exist on disk", ", ".join(j["report_files"]))

    rid = None
    if args.chat:
        print("== 9. ONE real chat call (Gemini) as employee")
        r = http.post("/chat", headers=hdr["employee"], json={"question": QUESTION})
        if r.status_code != 200:
            check(False, "POST /chat (employee, VPN on Windows)", f"status={r.status_code} code={err_code(r)} "
                  f"message={r.json().get('error', {}).get('message')}")
            print("Stopping: the model call failed. Nothing was retried.")
            return summary(started)
        j = r.json()
        rid = j["request_id"]
        docs = sorted({c.get("document") or c.get("document_name") or c.get("source_type") for c in j["citations"]})
        check(j["outcome"] == "answered" and bool(j["citations"]), "chat answered with citations", f"outcome={j['outcome']} "
              f"citations={docs} llm_calls={j['usage']['llm_calls']} models={j['models']}")
        check(j["request_id"] == r.headers.get("x-request-id"), "request id: body == X-Request-ID header")
        print("      answer: " + " ".join(j["answer"].split())[:600])
        a = http.get(f"/audit/{rid}", headers=hdr["employee"])
        check(a.status_code == 200 and a.json().get("user_id") == "demo-employee", "owner reads own audit record",
              f"route={a.json().get('route')} nodes={[e['node'] for e in a.json().get('trace', [])]}")
        check(http.get(f"/audit/{rid}", headers=hdr["it_staff"]).status_code == 404, "another user -> audit 404")
        check(http.get(f"/audit/{rid}", headers=hdr["admin"]).status_code == 200, "admin reads any audit record")
        fb = http.post("/feedback", headers=hdr["employee"], json={"request_id": rid, "rating": 1, "comment": "verify run"})
        check(fb.status_code == 201, "feedback on own answer", f"status={fb.status_code}")
        check(http.post("/feedback", headers=hdr["it_staff"], json={"request_id": rid, "rating": -1}).status_code == 404,
              "feedback on someone else's answer -> 404")
        print("== 10. credential refusal (must use 0 LLM calls)")
        r = http.post("/chat", headers=hdr["employee"], json={"question": CREDENTIAL_QUESTION})
        j = r.json()
        check(r.status_code == 200 and j.get("outcome") == "refused" and j["usage"]["llm_calls"] == 0,
              "credential request refused", f"outcome={j.get('outcome')} llm_calls={j.get('usage', {}).get('llm_calls')}")
    else:
        print("== 9/10. live chat skipped (run with --chat)")

    if args.server_log:
        print("== 11. scan the server log")
        log = Path(args.server_log).read_text(encoding="utf-8", errors="replace")
        check(not any(t in log for t in tokens.values()), "no bearer token in the server log")
        check(FAKE_PASSWORD not in log, "fake password not in the server log")
        check(QUESTION not in log and CREDENTIAL_QUESTION not in log and "probe document" not in log.lower(),
              "no question or document text in the server log")
        lines = [json.loads(x) for x in log.splitlines() if x.startswith("{")]
        check(len(lines) > 20 and all("request_id" in x for x in lines if x.get("event") == "request"),
              "log is JSON lines with request ids", f"lines={len(lines)}")
        events = {}
        for x in lines:
            events[x.get("event")] = events.get(x.get("event"), 0) + 1
        print(f"      events: {events}")
    return summary(started)


def summary(started: float) -> int:
    failed = [n for ok, n in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed in {time.time() - started:.0f}s")
    for n in failed:
        print(f"FAILED: {n}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
