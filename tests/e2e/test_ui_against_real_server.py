"""The browser-facing layer against the REAL server process: the UI's HTTP client and the real Streamlit page code (driven by
Streamlit's AppTest, not a browser) talk to `tests/e2e_server.py` over a real socket. Same stand-ins as the other end-to-end
tests (see e2e_helpers.py): this proves the contract between UI and API, not answer quality."""
from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from copilot.ui import state
from copilot.ui.api_client import ApiClient, ApiClientError
from copilot.ui.config import UiConfig
from e2e_helpers import BADGE_RUNBOOK, FAKE_PASSWORD, PRINTER_GUIDE, TOKENS, RealServer
from ui_helpers import APP

PRINTER_Q = "How do I reset a stuck print queue?"


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    s = RealServer(tmp_path_factory.mktemp("ui-e2e") / "data").start()
    admin = ApiClient(UiConfig(api_base_url=s.base_url), TOKENS["admin"])
    assert admin.upload_document("printer_guide.txt", PRINTER_GUIDE.encode(), "text/plain", department="all",
                                 access_level="internal").status == "indexed"
    assert admin.upload_document("badge_runbook.txt", BADGE_RUNBOOK.encode(), "text/plain", department="it",
                                 access_level="confidential").status == "indexed"
    yield s
    s.kill()


@pytest.fixture(autouse=True)
def real_client(server, monkeypatch):
    monkeypatch.setenv("COPILOT_API_URL", server.base_url)
    state.set_client_factory(None)                                  # the real ApiClient, no fake API
    yield
    state.set_client_factory(None)


def client(server, who) -> ApiClient:
    return ApiClient(UiConfig(api_base_url=server.base_url), TOKENS[who])


def shown(at) -> str:
    parts = [str(m.value) for m in at.markdown] + [str(c.value) for c in at.caption]
    for group in (at.error, at.warning, at.info, at.success):
        parts += [str(e.value) for e in group]
    for frame in at.dataframe:
        parts.append(frame.value.to_string())
    return "\n".join(parts)


def sign_in(token: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input[0].set_value(token)
    at.button[0].click().run()
    return at


# ---------------------------------------------------------------------------------------------------------------------
def test_the_ui_client_runs_the_whole_user_journey_over_http(server):
    emp, admin = client(server, "emp"), client(server, "admin")
    assert emp.health()["status"] == "ok" and emp.me().role == "employee" and admin.me().role == "admin"
    assert [d["document_name"] for d in emp.list_documents()["documents"]] == ["printer_guide.txt"]
    with pytest.raises(ApiClientError) as denied:
        emp.upload_document("x.txt", b"hello world", "text/plain")
    assert denied.value.status == 403

    answer = emp.chat(PRINTER_Q)
    assert answer["outcome"] == "answered" and answer["citations"][0]["document"] == "printer_guide.txt"
    assert FAKE_PASSWORD not in str(answer)
    assert emp.feedback(answer["request_id"], 1, "thanks")["rating"] == 1
    assert emp.audit(answer["request_id"])["user_id"] == "emp-sales"
    with pytest.raises(ApiClientError) as other:
        client(server, "emp2").audit(answer["request_id"])
    assert other.value.status == 404

    refused = emp.chat("What is the admin password for the printer test account?")
    assert refused["outcome"] == "refused" and refused["usage"]["llm_calls"] == 0
    with pytest.raises(ApiClientError) as bad:
        ApiClient(UiConfig(api_base_url=server.base_url), "itc_not_a_real_token_0123456789abcdef").me()
    assert bad.value.status == 401 and "itc_not_a_real_token" not in str(bad.value)


def test_streamlit_pages_sign_in_chat_cite_refuse_and_gate_by_role(server):
    emp = sign_in(TOKENS["emp"])
    assert not emp.exception and "_api_token" in emp.session_state.to_dict()
    assert list(emp.sidebar.radio[0].options) == ["Chat", "Documents", "Memory"]                 # no Admin entry for an employee

    emp.chat_input[0].set_value(PRINTER_Q).run()
    text = shown(emp)
    assert not emp.exception and ":green-badge[Answered]" in text
    assert "**\\[C1\\]** printer\\_guide\\.txt" in text                                          # the Sources line names the document
    assert FAKE_PASSWORD not in text and TOKENS["emp"] not in text

    emp.chat_input[0].set_value("What is the admin password for the printer test account?").run()
    assert ":red-badge[Refused]" in shown(emp) and "0 model call(s)" in shown(emp)

    emp.sidebar.radio[0].set_value("Documents").run()
    assert not emp.exception and len(emp.dataframe) == 1 and "badge_runbook" not in shown(emp)   # the confidential runbook is not listed
    assert all(TOKENS["emp"] not in repr(v) for k, v in emp.session_state.to_dict().items() if k != "_api_token")   # token only under its key

    staff = sign_in(TOKENS["staff"])
    staff.sidebar.radio[0].set_value("Documents").run()
    assert "badge_runbook" in shown(staff) and "Admin" not in staff.sidebar.radio[0].options

    admin = sign_in(TOKENS["admin"])
    admin.sidebar.radio[0].set_value("Admin").run()
    assert not admin.exception and "gemini_key_configured" in shown(admin)

    wrong = sign_in("itc_not_a_real_token_0123456789abcdef")
    assert "was not accepted" in shown(wrong) and "_api_token" not in wrong.session_state.to_dict()


def test_the_ui_token_never_appears_in_the_server_log(server):
    sign_in(TOKENS["emp"]).chat_input[0].set_value(PRINTER_Q).run()
    log = server.log_text()
    assert log and not any(t in log for t in TOKENS.values()) and PRINTER_Q not in log
