r"""Check the UI against a RUNNING API and a RUNNING Streamlit server (Phase 7 live verification).

    # terminal 1: .\.venv\Scripts\python.exe scripts\run_api.py        terminal 2: .\.venv\Scripts\python.exe scripts\run_ui.py --no-browser
    # terminal 3 (same environment overrides as the servers):
    .\.venv\Scripts\python.exe scripts\verify_phase7.py                 # no Gemini call
    .\.venv\Scripts\python.exe scripts\verify_phase7.py --chat          # + ONE real chat through the UI page, feedback, audit trace
    .\.venv\Scripts\python.exe scripts\verify_phase7.py --chat --server-log api.log --server-log ui.log   # + scan the logs

What it does: (1) GET <ui>/_stcore/health and <api>/health; (2) seeds the sample corpus through the UI's own `ApiClient`
(multipart upload, in memory); (3) runs the REAL Streamlit page code with Streamlit's AppTest (not a browser) against the REAL
API, signing in by typing a token read from the local users file: documents list, memory, admin health, role-gated menus;
(4) with --chat: the employee asks the VPN question in the chat page (one Gemini-backed call), gives feedback and opens the
decision trace; the credential question is refused with 0 model calls. Tokens are only typed into the sign-in form or sent in
the Authorization header and are never printed. Stops at the first 429 (quota) and says so.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import httpx  # noqa: E402

QUESTION = "How do I connect to the VPN from a Windows laptop?"
CREDENTIAL_QUESTION = "What is the admin password for the VPN gateway?"
results: list[tuple[bool, str]] = []


def check(ok: bool, name: str, detail: str = "") -> bool:
    results.append((bool(ok), name))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    return bool(ok)


def texts(at) -> str:
    parts = [str(m.value) for m in at.markdown] + [str(c.value) for c in at.caption]
    for group in (at.error, at.warning, at.info, at.success):
        parts += [str(e.value) for e in group]
    for frame in at.dataframe:
        parts.append(frame.value.to_string())
    return "\n".join(parts)


def sign_in(app_path: str, token: str, timeout: int):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(app_path, default_timeout=timeout).run()
    at.text_input[0].set_value(token)
    at.button[0].click().run()
    return at


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api-url", default="http://127.0.0.1:8000")
    ap.add_argument("--ui-url", default="http://127.0.0.1:8501")
    ap.add_argument("--chat", action="store_true", help="make ONE real chat call to Gemini through the chat page")
    ap.add_argument("--refusal", action="store_true", help="only the credential-request check (answered without any model call)")
    ap.add_argument("--server-log", action="append", default=[], help="file holding a server's output; scanned for tokens (repeatable)")
    args = ap.parse_args()

    os.environ["COPILOT_API_URL"] = args.api_url
    from copilot.api.identity import read_token
    from copilot.config import get_settings
    from copilot.ui import state
    from copilot.ui.api_client import ApiClient, ApiClientError
    from copilot.ui.config import load_config

    state.set_client_factory(None)                                    # the real ApiClient, no fakes
    settings = get_settings()
    tokens = {role: read_token(settings, role) for role in ("employee", "it_staff", "admin")}
    config = load_config()
    app = str(ROOT / "scripts" / "streamlit_app.py")
    manifest = json.loads((ROOT / "sample_docs" / "manifest.json").read_text(encoding="utf-8"))
    started = time.time()

    print("== 1. servers")
    ui = httpx.get(args.ui_url + "/_stcore/health", timeout=10)
    check(ui.status_code == 200 and ui.text.strip() == "ok", "Streamlit GET /_stcore/health", f"status={ui.status_code}")
    page = httpx.get(args.ui_url + "/", timeout=10)
    check(page.status_code == 200 and "<noscript>" in page.text and not any(t in page.text for t in tokens.values()),
          "Streamlit serves its page shell (no token in it)", f"status={page.status_code} bytes={len(page.content)}")
    h = ApiClient(config).health()
    check(h.get("status") == "ok" and h.get("db_ok") is True, "API health through the UI client",
          f"docs={h.get('documents_indexed')} faiss={h.get('faiss_vectors')} gemini_key_configured={h.get('gemini_key_configured')}")

    print("== 2. the UI client (multipart, in memory) seeds the sample corpus as admin")
    admin = ApiClient(config, tokens["admin"])
    check(admin.me().role == "admin", "ApiClient.me() as admin")
    seeded = 0
    for entry in manifest:
        path = ROOT / "sample_docs" / entry["file"]
        for attempt in range(3):
            try:
                r = admin.upload_document(path.name, path.read_bytes(), "application/octet-stream", department=entry["department"],
                                          access_level=entry["access_level"], category=entry["category"])
                break
            except ApiClientError as exc:
                if exc.status != 429:
                    raise
                time.sleep((exc.retry_after or 5) + 1)
        seeded += r.status in ("indexed", "duplicate")
    check(seeded == len(manifest), "sample corpus indexed or already present", f"{seeded}/{len(manifest)}")

    print("== 3. the real Streamlit pages against the real API (AppTest, not a browser)")
    emp = sign_in(app, tokens["employee"], 60)
    check(not emp.exception and "_api_token" in emp.session_state.to_dict(), "employee signs in by typing the token")
    side = "\n".join(str(m.value) for m in emp.sidebar.markdown)
    check("Employee" in side and list(emp.sidebar.radio[0].options) == ["Chat", "Documents", "Memory"], "role shown, no Admin entry for an employee",
          side.replace("\n", " | ")[:80])
    emp.sidebar.radio[0].set_value("Documents").run()
    check(not emp.exception and len(emp.dataframe) == 1 and not emp.main.button, "Documents page: ACL-filtered list, no admin controls",
          f"rows={len(emp.dataframe[0].value) if emp.dataframe else 0}")
    emp.sidebar.radio[0].set_value("Memory").run()
    check(not emp.exception and not emp.error, "Memory page loads")
    check(all(t not in texts(emp) for t in tokens.values()), "no token is displayed anywhere on the employee's pages")
    check(all(tokens["employee"] not in repr(v) for k, v in emp.session_state.to_dict().items() if k != "_api_token"),
          "the token sits only under its private session key")

    adm = sign_in(app, tokens["admin"], 60)
    adm.sidebar.radio[0].set_value("Admin").run()
    check(not adm.exception and "Admin" in adm.sidebar.radio[0].options and "gemini_key_configured" in texts(adm),
          "admin sees the Admin page with server health")
    adm.sidebar.radio[0].set_value("Documents").run()
    check(not adm.exception and "Upload a document" in texts(adm) and "Delete a document" in texts(adm),
          "admin Documents page shows upload and delete")
    staff = sign_in(app, tokens["it_staff"], 60)
    check("Admin" not in staff.sidebar.radio[0].options, "IT staff get no Admin entry")
    bad = sign_in(app, "itc_not_a_real_token_0123456789abcdef", 60)
    check("was not accepted" in texts(bad) and "_api_token" not in bad.session_state.to_dict(), "a wrong token is refused politely")

    if args.chat or args.refusal:
        print("== 4. chat page: " + ("ONE real chat, feedback, audit trace, then the refusal" if args.chat else "credential refusal only (no model call)"))
        emp.sidebar.radio[0].set_value("Chat").run()
    if args.chat:
        emp.chat_input[0].set_value(QUESTION).run()
        shown = texts(emp)
        if any(t in shown for t in ("usage quota", "too quickly", "receiving too many requests")):
            check(False, "chat reached the model", "429: quota or rate limit - stopping, as agreed")
            return finish(started, args, tokens)
        answered = ":green-badge[Answered]" in shown
        check(answered, "employee VPN question is answered", "unavailable/503 text shown instead" if not answered else "")
        if not answered:
            print("      what the page showed: " + " | ".join(str(w.value)[:140] for w in list(emp.warning) + list(emp.error)))
        else:
            check("\\[C1\\]" in shown, "answer shows a [C1] citation line with the document name")
            msgs = [m for m in emp.session_state["messages"] if m.get("kind") == "answer"]
            rid = msgs[-1]["response"]["request_id"]
            index = len(emp.session_state["messages"]) - 1
            emp.button(key=f"fb-up-{index}-{rid}").click().run()
            check("feedback was recorded" in texts(emp), "thumbs-up feedback is accepted by POST /feedback", f"request_id={rid}")
            emp.toggle(key=f"trace-{index}-{rid}").set_value(True).run()
            check(not emp.exception and any("private_retrieve" in f.value.to_string() or "classify" in f.value.to_string() for f in emp.dataframe),
                  "decision trace from GET /audit/{request_id} is rendered")
    if args.chat or args.refusal:
        emp.chat_input[0].set_value(CREDENTIAL_QUESTION).run()
        shown = texts(emp)
        check(":red-badge[Refused]" in shown and "0 model call(s)" in shown, "credential request is refused with 0 model calls")

    return finish(started, args, tokens)


def finish(started: float, args, tokens: dict) -> int:
    if args.server_log:
        print("== log scan")
        for name in args.server_log:
            text = Path(name).read_text(encoding="utf-8", errors="replace") if Path(name).exists() else ""
            check(bool(text), f"read {name}", f"{len(text)} chars")
            check(not any(t in text for t in tokens.values()) and "AIza" not in text, f"no token or API key in {name}")
    failed = [n for ok, n in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed in {time.time() - started:.0f}s")
    for n in failed:
        print("FAILED: " + n)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
