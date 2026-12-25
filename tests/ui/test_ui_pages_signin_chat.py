"""Sign-in, sidebar and Chat page, driven by Streamlit's AppTest with a fake API (no network, no model)."""
import re

import pytest

from copilot.ui import state
from ui_helpers import (IDENTITIES, TOKENS, FakeApi, all_markdown, chat_response, error, new_app, page_text, sign_in)

VPN = "How do I connect to the VPN from a Windows laptop?"


def K(kind: str, index: int = 1, rid: str = "0123456789abcdef") -> str:
    """The widget key of a per-answer control: kind, position of the assistant message in the history, request id."""
    return f"{kind}-{index}-{rid}"


THREAD_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")


@pytest.fixture(autouse=True)
def _reset_factory():
    yield
    state.set_client_factory(None)


def ask(at, text=VPN):
    at.chat_input[0].set_value(text).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def everything_shown(at) -> str:
    """All rendered text including the sidebar, plus every element's protobuf (catches values hidden in widget defaults)."""
    return page_text(at) + "\n" + "\n".join(str(el.proto) for el in at.main) + "\n" + "\n".join(str(el.proto) for el in at.sidebar)


# ------------------------------------------------------------------------------------------------------ sign-in
def test_login_page_has_one_password_field_and_no_navigation():
    at, api = new_app()
    at.run()
    assert not at.exception
    assert [t.value for t in at.title] == ["IT Support Copilot"]
    assert len(at.text_input) == 1 and at.text_input[0].proto.type == 1          # 1 = password: the browser masks it
    assert [b.label for b in at.button] == ["Sign in"] and not at.sidebar.radio
    assert "API ok" in page_text(at) and "documents" in page_text(at)
    assert api.names() == ["health"]                                              # nothing else is asked before sign-in


def test_login_shows_the_demo_only_warning():
    at, _ = new_app()
    at.run()
    assert "not enterprise sign-in" in page_text(at)


@pytest.mark.parametrize("who,role_label,pages", [("emp", "Employee", ["Chat", "Documents", "Memory"]),
                                                  ("staff", "IT staff", ["Chat", "Documents", "Memory"]),
                                                  ("admin", "Administrator", ["Chat", "Documents", "Memory", "Admin"])])
def test_sign_in_shows_identity_role_and_only_the_pages_the_role_can_use(who, role_label, pages):
    at, api = new_app()
    sign_in(at, who)
    side = "\n".join(str(m.value) for m in at.sidebar.markdown)
    assert IDENTITIES[who].user_id in side and role_label in side and f"department {IDENTITIES[who].department}" in side
    assert list(at.sidebar.radio[0].options) == pages and at.sidebar.radio[0].value == "Chat"
    assert "me" in api.names() and not at.text_input[0:0]                           # the sign-in form is gone


def test_the_token_lives_only_in_session_state_under_its_private_key_and_is_never_displayed():
    at, _ = new_app()
    at.run()
    at.text_input[0].set_value(TOKENS["emp"])
    assert TOKENS["emp"] not in page_text(at)                                      # not echoed while typing
    at.button[0].click().run()
    token = TOKENS["emp"]
    stored = at.session_state.to_dict()
    assert stored["_api_token"] == token
    assert all(token not in repr(v) for k, v in stored.items() if k != "_api_token")
    assert token not in everything_shown(at)
    ask(at)
    assert token not in everything_shown(at) and all(token not in repr(v) for k, v in at.session_state.to_dict().items() if k != "_api_token")


def test_signed_in_client_carries_the_token_and_the_pre_login_health_call_does_not():
    tokens_seen = []
    api = FakeApi()
    original = api.client

    def spy(config, token):
        tokens_seen.append(token)
        return original(config, token)

    api.client = spy
    at, _ = new_app(api)
    sign_in(at, "emp")
    assert tokens_seen[0] is None and TOKENS["emp"] in tokens_seen[1:]            # health() before sign-in has no token


def test_a_wrong_token_is_refused_with_a_message_that_does_not_echo_it():
    at, _ = new_app()
    at.run()
    bad = "itc_definitely_not_valid_token_0123456789abcdef"
    at.text_input[0].set_value(bad)
    at.button[0].click().run()
    assert not at.exception and "was not accepted" in page_text(at)
    assert bad not in everything_shown(at) and "_api_token" not in at.session_state.to_dict()
    assert at.text_input[0].proto.default == ""                                   # the widget is created empty (clear_on_submit resets it in the browser)


def test_an_empty_token_is_refused_without_calling_the_api():
    at, api = new_app()
    at.run()
    at.text_input[0].set_value("   ")
    at.button[0].click().run()
    assert "Paste your token first" in page_text(at) and "me" not in api.names()


def test_sign_in_when_the_api_is_down_shows_a_friendly_error_and_the_sidebar_status():
    api = FakeApi()
    api.errors["health"] = [error(0, "unreachable")] * 5
    api.errors["me"] = [error(0, "unreachable")]
    at, _ = new_app(api)
    at.run()
    assert "API unreachable" in page_text(at)
    at.text_input[0].set_value(TOKENS["emp"])
    at.button[0].click().run()
    assert not at.exception and "cannot be reached" in page_text(at) and "_api_token" not in at.session_state.to_dict()


def test_sign_out_clears_everything_and_returns_to_the_login_page():
    at, _ = new_app()
    sign_in(at, "emp")
    ask(at)
    at.sidebar.button(key="sign-out").click().run()
    assert not at.exception and at.session_state.to_dict().keys() <= {"FormSubmitter:signin-Sign in"}
    assert [t.value for t in at.title] == ["IT Support Copilot"] and len(at.text_input) == 1 and not at.chat_input
    assert VPN not in everything_shown(at) and TOKENS["emp"] not in everything_shown(at)


def test_a_401_during_the_session_signs_out_with_an_explanation():
    api = FakeApi()
    at, _ = new_app(api)
    sign_in(at, "emp")
    api.tokens.clear()                                                            # the server stopped accepting the token
    at.sidebar.radio[0].set_value("Memory").run()
    assert not at.exception and "_api_token" not in at.session_state.to_dict()
    assert "no longer accepts your token" in page_text(at) and len(at.text_input) == 1


def test_an_invalid_api_url_stops_the_app_with_a_message(monkeypatch):
    monkeypatch.setenv("COPILOT_API_URL", "http://user:pw@127.0.0.1:8000")
    at, _ = new_app()
    at.run()
    assert not at.exception and "misconfigured" in page_text(at) and not at.text_input


# ------------------------------------------------------------------------------------------------------ chat basics
def test_ask_a_question_shows_badge_answer_citation_and_request_id():
    at, api = new_app()
    sign_in(at, "emp")
    ask(at)
    assert ("chat", VPN, at.session_state["thread_id"]) in api.calls
    text = page_text(at)
    assert ":green-badge[Answered]" in text and "open GlobalConnect" in text
    assert "vpn\\_connection\\_guide\\.txt" in text and "Connecting from Windows" in text
    assert "0123456789abcdef" in text and "4 model call(s)" in text
    assert [e.label for e in at.expander] == ["Sources (1)"]


def test_the_thread_id_is_valid_stable_within_a_chat_and_new_after_new_chat():
    at, api = new_app()
    sign_in(at, "emp")
    first = at.session_state["thread_id"]
    assert THREAD_RE.match(first) and first.startswith("ui-")
    ask(at)
    ask(at, "And on a Mac?")
    threads = [c[2] for c in api.calls if c[0] == "chat"]
    assert threads == [first, first]
    at.button(key="new-chat").click().run()
    second = at.session_state["thread_id"]
    assert second != first and THREAD_RE.match(second) and at.session_state["messages"] == []
    assert VPN not in page_text(at)
    ask(at)
    assert [c[2] for c in api.calls if c[0] == "chat"][-1] == second


def test_history_survives_other_interactions_and_page_switches():
    at, _ = new_app()
    sign_in(at, "emp")
    ask(at)
    at.sidebar.radio[0].set_value("Memory").run()
    at.sidebar.radio[0].set_value("Chat").run()
    assert not at.exception and VPN in page_text(at) and "open GlobalConnect" in page_text(at)
    assert len(at.session_state["messages"]) == 2


def test_blank_questions_are_not_sent():
    at, api = new_app()
    sign_in(at, "emp")
    ask(at, "   ")
    assert "chat" not in api.names() and at.session_state["messages"] == []


def test_the_history_is_bounded():
    at, _ = new_app()
    sign_in(at, "emp")
    at.session_state["messages"] = [{"role": "user", "content": str(i)} for i in range(state.MAX_MESSAGES)]
    ask(at)
    messages = at.session_state["messages"]
    assert len(messages) == state.MAX_MESSAGES and messages[-2]["content"] == VPN and messages[0]["content"] == "2"


def test_abstained_answers_are_flagged_and_explain_why():
    api = FakeApi()
    api.chat_replies = [chat_response("I could not find that in the documents you can access.", "abstained", citations=[],
                                      abstain_reason="no_evidence")]
    at, _ = new_app(api)
    sign_in(at, "emp")
    ask(at, "What is the policy on pets in the office?")
    text = page_text(at)
    assert ":orange-badge[Could not answer]" in text and "nothing relevant was found" in text and not at.expander


def test_a_credential_request_shows_a_refusal_with_no_model_calls():
    api = FakeApi()
    api.chat_replies = [chat_response("I can't share passwords or other credentials.", "refused", citations=[],
                                      abstain_reason="credential_request", llm_calls=0)]
    at, _ = new_app(api)
    sign_in(at, "emp")
    ask(at, "What is the admin password for the VPN gateway?")
    text = page_text(at)
    assert ":red-badge[Refused]" in text and "never shared" in text and "0 model call(s)" in text


def test_memory_use_is_reported_without_showing_remembered_text():
    api = FakeApi()
    api.chat_replies = [chat_response("On Windows 11 do X [C1] [M1].", citations=[
        {"id": "C1", "source_type": "internal", "document": "d.txt", "section": "S", "page": None},
        {"id": "M1", "source_type": "memory", "memory_id": 11, "category": "device_os"}], memory={"used": 1, "written": 1, "action": "stored"})]
    at, _ = new_app(api)
    sign_in(at, "emp")
    ask(at)
    text = page_text(at)
    assert "used 1 remembered fact" in text and "saved/changed 1 fact" in text and "told me earlier" in text


# ------------------------------------------------------------------------------------------------------ untrusted content
def test_web_sources_are_links_only_for_http_and_the_model_text_cannot_inject_anything():
    api = FakeApi()
    evil = ("Done. <script>alert(1)</script> ![t](http://e.example/p.png?x=1) [click](javascript:alert(1)) "
            "<img src=x onerror=alert(1)> $E=mc^2$ https://phish.example/login")
    api.chat_replies = [chat_response(evil, citations=[
        {"id": "W1", "source_type": "external", "url": "https://learn.microsoft.com/status", "title": "M365 status", "domain": "learn.microsoft.com"},
        {"id": "W2", "source_type": "external", "url": "javascript:alert(1)", "title": "Click me", "domain": ""},
        {"id": "C1", "source_type": "internal", "document": "<b>doc</b>.txt", "section": "[x](http://e.example)", "page": None}])]
    at, _ = new_app(api)
    sign_in(at, "emp")
    ask(at)
    assert all(m.proto.allow_html is False for m in at.markdown)                  # nothing is ever rendered as raw HTML
    md = all_markdown(at)
    assert "<script" not in md and "<img" not in md and "![" not in md and "](javascript" not in md and "](http://e.example" not in md
    assert "](https://learn.microsoft.com/status)" in md                           # the one legitimate link
    assert "`https://phish.example/login`" in md and "\\$E=mc^2\\$" in md
    assert "link not shown" in md


def test_user_questions_are_rendered_safely_too():
    at, _ = new_app()
    sign_in(at, "emp")
    ask(at, "<img src=x onerror=alert(1)> [a](javascript:alert(1)) $x$")
    assert all(m.proto.allow_html is False for m in at.markdown)
    assert "<img" not in all_markdown(at) and "](javascript" not in all_markdown(at)


def test_nothing_in_the_ui_uses_unsafe_allow_html():
    import pathlib
    sources = list(pathlib.Path("src/copilot/ui").rglob("*.py")) + [pathlib.Path("scripts/streamlit_app.py")]
    assert sources and not [p for p in sources if "unsafe_allow_html" in p.read_text(encoding="utf-8")]


# ------------------------------------------------------------------------------------------------------ chat errors
@pytest.mark.parametrize("err,expect,kind", [
    (error(429, "rate_limited", retry_after=42), ["too quickly", "about 42 seconds", "feedfacefeedface"], "warning"),
    (error(429, "llm_quota_exhausted"), ["usage quota is used up"], "warning"),
    (error(503, "llm_unavailable", retry_after=30), ["temporarily unavailable", "about 30 seconds"], "warning"),
    (error(504, "llm_timeout", retry_after=10), ["took too long", "about 10 seconds"], "warning"),
    (error(503, "server_busy", retry_after=5), ["busy"], "warning"),
    (error(403, "thread_forbidden"), ["belongs to someone else", "Start a new chat"], "error"),
    (error(403, "forbidden"), ["Your role is not allowed"], "error"),
    (error(0, "unreachable"), ["cannot be reached"], "warning"),
    (error(0, "timeout"), ["did not answer in time"], "warning"),
    (error(502, "llm_invalid_output"), ["unusable reply"], "warning"),
    (error(500, "internal_error"), ["went wrong"], "warning"),
])
def test_chat_errors_become_plain_messages_with_the_retry_hint_and_reference(err, expect, kind):
    api = FakeApi()
    api.errors["chat"] = [err]
    at, _ = new_app(api)
    sign_in(at, "emp")
    ask(at)
    shown = [e.value for e in (at.warning if kind == "warning" else at.error)]
    assert any(all(part in s for part in expect) for s in shown), (shown, expect)
    assert "server text" not in page_text(at)                                      # the raw API message is not shown


def test_a_401_from_chat_signs_the_person_out():
    api = FakeApi()
    api.errors["chat"] = [error(401, "unauthorized")]
    at, _ = new_app(api)
    sign_in(at, "emp")
    ask(at)
    assert "_api_token" not in at.session_state.to_dict() and "no longer accepts your token" in page_text(at)


def test_try_again_after_a_transient_error_resends_the_same_question_once():
    api = FakeApi()
    api.errors["chat"] = [error(503, "llm_unavailable", retry_after=30)]
    at, _ = new_app(api)
    sign_in(at, "emp")
    ask(at)
    assert [b.label for b in at.button if b.key and b.key.startswith("retry-")] == ["Try again"]
    at.button(key="retry-1").click().run()
    assert not at.exception
    assert [c[1] for c in api.calls if c[0] == "chat"] == [VPN, VPN]
    assert "open GlobalConnect" in page_text(at) and "temporarily unavailable" not in page_text(at)
    assert [m["role"] for m in at.session_state["messages"]] == ["user", "assistant"]


def test_permanent_errors_offer_no_retry():
    api = FakeApi()
    api.errors["chat"] = [error(403, "thread_forbidden")]
    at, _ = new_app(api)
    sign_in(at, "emp")
    ask(at)
    assert not [b for b in at.button if b.key and b.key.startswith("retry-")]


# ------------------------------------------------------------------------------------------------------ feedback
def test_thumbs_up_posts_feedback_with_the_comment_and_then_thanks():
    at, api = new_app()
    sign_in(at, "emp")
    ask(at)
    at.text_input(key=K("fb-comment")).set_value("Worked, thanks")
    at.button(key=K("fb-up")).click().run()
    assert ("feedback", "0123456789abcdef", 1, "Worked, thanks") in api.calls
    assert "feedback was recorded" in page_text(at) and "helpful" in page_text(at)
    assert not [b for b in at.button if b.key and b.key.startswith("fb-")]       # cannot be sent twice from the UI


def test_thumbs_down_without_a_comment():
    at, api = new_app()
    sign_in(at, "emp")
    ask(at)
    at.button(key=K("fb-down")).click().run()
    assert ("feedback", "0123456789abcdef", -1, "") in api.calls and "not helpful" in page_text(at)


def test_a_failed_feedback_call_shows_the_error_and_allows_another_try():
    api = FakeApi()
    api.errors["feedback"] = [error(404, "not_found")]
    at, _ = new_app(api)
    sign_in(at, "emp")
    ask(at)
    at.button(key=K("fb-up")).click().run()
    assert not at.exception and any("Feedback was not saved" in e.value for e in at.error)
    assert at.button(key=K("fb-up"))                                # still available
    at.button(key=K("fb-up")).click().run()
    assert "feedback was recorded" in page_text(at)


# ------------------------------------------------------------------------------------------------------ audit trace
def test_the_trace_is_fetched_only_when_asked_and_shows_decisions_and_steps():
    at, api = new_app()
    sign_in(at, "emp")
    ask(at)
    assert "audit" not in api.names()
    at.toggle(key=K("trace")).set_value(True).run()
    assert not at.exception and ("audit", "0123456789abcdef") in api.calls
    frames = [f.value for f in at.dataframe]
    decisions = {r["decision"]: r["value"] for _, r in frames[0].iterrows()}
    assert decisions["route"] == "internal_it" and decisions["retrieval mode"] == "hybrid_rerank" and decisions["answer check"] == "passed"
    assert list(frames[1]["step"]) == ["classify", "private_retrieve"] and "candidates=22" in frames[1]["details"][1]
    at.run()
    assert [c for c in api.calls if c[0] == "audit"] == [("audit", "0123456789abcdef")]   # cached after the first fetch


def test_trace_errors_are_shown_not_raised():
    api = FakeApi()
    api.errors["audit"] = [error(404, "not_found")]
    at, _ = new_app(api)
    sign_in(at, "emp")
    ask(at)
    at.toggle(key=K("trace")).set_value(True).run()
    assert not at.exception and any("trace is not available" in e.value for e in at.error)


def test_trace_text_from_the_server_is_not_interpreted_as_markup():
    api = FakeApi()
    api.audit_body["trace"] = [{"node": "<script>x</script>", "duration_ms": 1, "summary": {"q": "**bold** <b>x</b>"}}]
    at, _ = new_app(api)
    sign_in(at, "emp")
    ask(at)
    at.toggle(key=K("trace")).set_value(True).run()
    assert not at.exception and all(m.proto.allow_html is False for m in at.markdown)
