"""Documents, Memory and Admin pages plus the architecture rules of the UI package (AppTest with a fake API)."""
import ast
import pathlib
import re

import pytest

from copilot.ui import state
from copilot.ui.api_client import UploadResult
from copilot.ui.pages import documents
from ui_helpers import FakeApi, FakeUpload, TOKENS, error, new_app, page_text, sign_in

SRC = pathlib.Path("src/copilot/ui")
GOOD = ("Printer setup guide for the third floor. " * 20).encode()


@pytest.fixture(autouse=True)
def _reset_factory():
    yield
    state.set_client_factory(None)


def open_page(at, name):
    at.sidebar.radio[0].set_value(name).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def table_text(at) -> str:
    return "\n".join(f.value.to_string() for f in at.dataframe)


def columns(at) -> list[str]:
    return list(at.dataframe[0].value.columns)


# ------------------------------------------------------------------------------------------------------ documents: listing
def test_employee_sees_the_list_without_admin_columns_or_controls():
    at, api = new_app()
    sign_in(at, "emp")
    open_page(at, "Documents")
    assert ("list_documents", False) in api.calls
    assert "vpn_connection_guide.txt" in table_text(at) and "password_policy.txt" in table_text(at)
    assert "Uploaded by" not in columns(at) and "Secrets redacted" not in columns(at) and "Error" not in columns(at)
    assert not at.main.checkbox and not at.main.button and not at.main.selectbox and "Upload a document" not in page_text(at)
    assert "2 document(s) visible to your role" in page_text(at)


def test_it_staff_get_no_admin_controls_either():
    at, _ = new_app()
    sign_in(at, "staff")
    open_page(at, "Documents")
    assert not at.main.checkbox and not at.main.button and "Delete a document" not in page_text(at)


def test_admin_sees_admin_columns_upload_form_delete_section_and_the_include_all_switch():
    at, api = new_app()
    sign_in(at, "admin")
    open_page(at, "Documents")
    assert {"Uploaded by", "Secrets redacted", "Flagged chunks", "Error"} <= set(columns(at))
    text = page_text(at)
    assert "Upload a document" in text and "Delete a document" in text and at.checkbox(key="docs-include-all")
    at.checkbox(key="docs-include-all").check().run()
    assert ("list_documents", True) in api.calls


def test_the_listing_error_is_shown_not_raised():
    api = FakeApi()
    api.errors["list_documents"] = [error(503, "server_busy", retry_after=5)]
    at, _ = new_app(api)
    sign_in(at, "emp")
    open_page(at, "Documents")
    assert not at.exception and any("could not be loaded" in w.value and "busy" in w.value for w in at.warning)


def test_document_names_from_the_server_are_not_interpreted_as_markup():
    api = FakeApi()
    api.docs[0]["document_name"] = "<script>alert(1)</script>**x**.txt"
    at, _ = new_app(api)
    sign_in(at, "admin")
    open_page(at, "Documents")
    assert not at.exception and all(m.proto.allow_html is False for m in at.markdown)       # dataframe cells are plain text


# ------------------------------------------------------------------------------------------------------ documents: upload
def with_upload(monkeypatch, upload):
    monkeypatch.setattr(documents, "file_input", lambda label, extensions, key=None: upload)


def submit_upload(at, **fields):
    submit = [b for b in at.button if b.label == "Upload and index"][0]
    submit.click().run()
    assert not at.exception, [e.value for e in at.exception]


def test_upload_sends_the_bytes_from_memory_with_the_chosen_fields_and_reports_the_redactions(monkeypatch):
    with_upload(monkeypatch, FakeUpload("printers.txt", GOOD))
    at, api = new_app()
    sign_in(at, "admin")
    open_page(at, "Documents")
    at.text_input[0].set_value("IT")
    at.text_input[1].set_value("Hardware")
    submit_upload(at)
    call = [c for c in api.calls if c[0] == "upload_document"][0]
    assert call[1] == "printers.txt" and call[2] == GOOD and call[3] == "text/plain"
    assert call[4] == {"department": "it", "access_level": "internal", "category": "Hardware", "replaces_document_id": None}
    text = page_text(at)
    assert "Indexed new\\.txt as version 1" in text and "2 secret-looking value(s) were redacted" in text and "1 chunk(s)" in text
    assert at.session_state["upload_nonce"] == 1                      # a fresh uploader replaces the used one


@pytest.mark.parametrize("result,expect", [
    (UploadResult(200, "duplicate", document_id="doc_cccccccccccccccc", duplicate=True), "identical content is already indexed"),
    (UploadResult(409, "possible_new_version", candidate_document_id="doc_aaaaaaaaaaaaaaaa", request_id="r" * 16),
     "choose it under 'This replaces an existing document'"),
    (UploadResult(422, "failed", error_code="bad_content", message="corrupt", request_id="r" * 16), "does not match its type"),
    (UploadResult(422, "failed", error_code="extraction_failed", request_id="r" * 16), "No text could be read"),
    (UploadResult(422, "failed", error_code="something_new", request_id="r" * 16), "could not be indexed"),
])
def test_every_upload_outcome_has_its_own_message(monkeypatch, result, expect):
    with_upload(monkeypatch, FakeUpload("a.txt", GOOD))
    api = FakeApi()
    api.upload_result = result
    at, _ = new_app(api)
    sign_in(at, "admin")
    open_page(at, "Documents")
    submit_upload(at)
    assert expect.lower() in page_text(at).lower()
    assert "upload_nonce" not in at.session_state.to_dict()           # only a successful index resets the uploader


def test_replacing_a_document_sends_its_id(monkeypatch):
    with_upload(monkeypatch, FakeUpload("vpn_connection_guide.txt", GOOD))
    at, api = new_app()
    sign_in(at, "admin")
    open_page(at, "Documents")
    next(s for s in at.selectbox if s.label.startswith("This replaces")).select("doc_aaaaaaaaaaaaaaaa")
    next(s for s in at.selectbox if s.label == "Access level").select("confidential")
    submit_upload(at)
    call = [c for c in api.calls if c[0] == "upload_document"][0]
    assert call[4]["replaces_document_id"] == "doc_aaaaaaaaaaaaaaaa" and call[4]["access_level"] == "confidential"


def test_no_file_wrong_type_or_oversized_file_never_reach_the_api(monkeypatch):
    for upload, message in ((None, "Choose a file first"), (FakeUpload("tool.exe", b"MZ"), "Unsupported file type"),
                            (FakeUpload("big.txt", b"x" * (21 * 1024 * 1024)), "larger than 20 MB"), (FakeUpload("noext", b"hi"), "Unsupported file type")):
        with_upload(monkeypatch, upload)
        at, api = new_app()
        sign_in(at, "admin")
        open_page(at, "Documents")
        submit_upload(at)
        assert message in "\n".join(e.value for e in at.error) and "upload_document" not in api.names()


def test_an_upload_refused_by_the_api_is_a_message_not_a_crash(monkeypatch):
    for exc, expect in ((error(403, "forbidden"), "Your role is not allowed"), (error(413, "too_large"), "larger than the server allows"),
                        (error(429, "rate_limited", retry_after=20), "about 20 seconds"), (error(415, "unsupported_type"), "PDF, DOCX or TXT"),
                        (error(422, "validation_error", details=[{"field": "department"}]), "department")):
        with_upload(monkeypatch, FakeUpload("a.txt", GOOD))
        api = FakeApi()
        api.errors["upload_document"] = [exc]
        at, _ = new_app(api)
        sign_in(at, "admin")
        open_page(at, "Documents")
        submit_upload(at)
        shown = [e.value for e in list(at.error) + list(at.warning)]
        assert any("The upload failed" in s and expect in s for s in shown), (exc.code, shown)


# ------------------------------------------------------------------------------------------------------ documents: delete
def test_delete_needs_a_confirmation_and_cancel_deletes_nothing():
    at, api = new_app()
    sign_in(at, "admin")
    open_page(at, "Documents")
    at.button(key="delete-doc_aaaaaaaaaaaaaaaa-ask").click().run()
    assert "cannot be undone" in "\n".join(w.value for w in at.warning) and "delete_document" not in api.names()
    at.button(key="delete-doc_aaaaaaaaaaaaaaaa-no").click().run()
    assert "delete_document" not in api.names() and not any("cannot be undone" in w.value for w in at.warning)
    assert at.button(key="delete-doc_aaaaaaaaaaaaaaaa-ask")                       # back to the first step


def test_confirming_deletes_through_the_api_and_refreshes_the_list():
    at, api = new_app()
    sign_in(at, "admin")
    open_page(at, "Documents")
    at.button(key="delete-doc_aaaaaaaaaaaaaaaa-ask").click().run()
    at.button(key="delete-doc_aaaaaaaaaaaaaaaa-yes").click().run()
    assert not at.exception and ("delete_document", "doc_aaaaaaaaaaaaaaaa") in api.calls
    assert "vpn_connection_guide.txt" not in table_text(at) and "password_policy.txt" in table_text(at)
    assert any("Deleted vpn_connection_guide.txt" in s.value for s in at.success)
    assert not at.session_state.to_dict().get("_confirm_delete-doc_aaaaaaaaaaaaaaaa")


def test_a_failed_delete_shows_the_reason():
    api = FakeApi()
    api.errors["delete_document"] = [error(404, "not_found")]
    at, _ = new_app(api)
    sign_in(at, "admin")
    open_page(at, "Documents")
    at.button(key="delete-doc_aaaaaaaaaaaaaaaa-ask").click().run()
    at.button(key="delete-doc_aaaaaaaaaaaaaaaa-yes").click().run()
    assert not at.exception and any("The document was not deleted" in e.value and "not found" in e.value for e in at.error)


def test_the_api_answers_403_even_if_the_ui_were_bypassed():
    """The UI hides admin controls, but enforcement is the API's: a forced call as an employee is a 403 the page can show."""
    api = FakeApi()
    api.errors["list_documents"] = [error(403, "forbidden")]
    at, _ = new_app(api)
    sign_in(at, "admin")
    open_page(at, "Documents")
    assert not at.exception and any("Your role is not allowed" in e.value for e in at.error)


# ------------------------------------------------------------------------------------------------------ memory
def test_memory_lists_facts_with_category_and_date():
    at, api = new_app()
    sign_in(at, "emp")
    open_page(at, "Memory")
    text = page_text(at)
    assert "Uses Windows 11" in text and "Has a ThinkPad X1" in text and "device\\_os" in text and "2026\\-12\\-10" in text
    assert at.button(key="memory-delete-11") and at.button(key="memory-delete-14")


def test_empty_memory_has_an_explanation_and_no_forget_everything_button():
    api = FakeApi()
    api.facts = []
    at, _ = new_app(api)
    sign_in(at, "emp")
    open_page(at, "Memory")
    assert "Nothing is saved about you yet" in page_text(at) and not [b for b in at.button if b.key and "forget-all" in b.key]


def test_deleting_one_fact():
    at, api = new_app()
    sign_in(at, "emp")
    open_page(at, "Memory")
    at.button(key="memory-delete-11").click().run()
    assert ("delete_memory", 11) in api.calls and "Uses Windows 11" not in page_text(at) and "Has a ThinkPad X1" in page_text(at)
    assert any("Deleted that fact" in s.value for s in at.success)


def test_forget_by_phrase_and_the_too_short_phrase():
    at, api = new_app()
    sign_in(at, "emp")
    open_page(at, "Memory")
    at.text_input[0].set_value("ab")
    [b for b in at.button if b.label == "Forget it"][0].click().run()
    assert "forget" not in api.names() and "at least 3 characters" in "\n".join(e.value for e in at.error)
    at.text_input[0].set_value("thinkpad")
    [b for b in at.button if b.label == "Forget it"][0].click().run()
    assert ("forget", "thinkpad", False) in api.calls and "Has a ThinkPad X1" not in page_text(at) and "Uses Windows 11" in page_text(at)


def test_forget_everything_needs_confirmation():
    at, api = new_app()
    sign_in(at, "emp")
    open_page(at, "Memory")
    at.button(key="forget-all-ask").click().run()
    assert "forget" not in api.names() and "cannot be undone" in "\n".join(w.value for w in at.warning)
    at.button(key="forget-all-no").click().run()
    assert "forget" not in api.names()
    at.button(key="forget-all-ask").click().run()
    at.button(key="forget-all-yes").click().run()
    assert ("forget", None, True) in api.calls and "Nothing is saved about you yet" in page_text(at)


def test_memory_text_cannot_inject_markup_or_links():
    api = FakeApi()
    api.facts = [{"id": 1, "position": 1, "category": "x", "text": "**pwn** [a](http://e.example) <img src=x> :red[big] $y$",
                  "created_at": "t", "updated_at": "u"}]
    at, _ = new_app(api)
    sign_in(at, "emp")
    open_page(at, "Memory")
    md = "\n".join(str(m.value) for m in at.markdown)
    assert all(m.proto.allow_html is False for m in at.markdown)
    assert not re.search(r"(?<!\\)[<\[\]()]", md.split("\n")[0]) or "\\[a\\]\\(http" in md      # every markup character is escaped
    assert "\\<img" in md and "\\*\\*pwn\\*\\*" in md and "\\:red" in md and "](http://e.example" not in md


def test_memory_errors_are_messages():
    api = FakeApi()
    api.errors["memory"] = [error(503, "llm_unavailable")]
    at, _ = new_app(api)
    sign_in(at, "emp")
    open_page(at, "Memory")
    assert not at.exception and any("could not be loaded" in w.value for w in at.warning)
    api.errors["delete_memory"] = [error(404, "not_found")]
    at.run()
    at.button(key="memory-delete-11").click().run()
    assert not at.exception and any("That fact was not deleted" in e.value for e in at.error)


# ------------------------------------------------------------------------------------------------------ admin
def test_only_administrators_get_the_admin_entry():
    for who, expected in (("emp", False), ("staff", False), ("admin", True)):
        at, _ = new_app()
        sign_in(at, who)
        assert ("Admin" in at.sidebar.radio[0].options) is expected


def test_the_menu_function_hides_admin_from_every_other_role_and_a_stale_page_value_falls_back_to_chat():
    from copilot.ui.app import pages_for
    assert pages_for("employee") == pages_for("it_staff") == ["Chat", "Documents", "Memory"]
    assert pages_for("admin")[-1] == "Admin" and pages_for("nonsense") == ["Chat", "Documents", "Memory"]
    at, api = new_app()
    sign_in(at, "admin")
    open_page(at, "Admin")
    at.sidebar.button(key="sign-out").click().run()
    sign_in(at, "emp")                                                            # a new session starts on Chat, not on Admin
    assert at.sidebar.radio[0].value == "Chat" and not {"run_evaluation", "reconcile"} & set(api.names())


def test_the_admin_page_itself_refuses_a_non_admin_identity_without_calling_the_api():
    from streamlit.testing.v1 import AppTest

    def script():
        from copilot.ui import state
        from copilot.ui.api_client import Identity
        from copilot.ui.config import UiConfig
        from copilot.ui.pages import admin
        cfg = UiConfig()
        admin.render(cfg, state.make_client(cfg, "tok"), Identity("u", "employee", "d"))

    api = FakeApi().install()
    at = AppTest.from_function(script, default_timeout=20).run()
    assert not at.exception and [e.value for e in at.error] == ["Only administrators can use this page."] and api.calls == []


def test_admin_page_shows_health_without_any_secret_values():
    at, api = new_app()
    sign_in(at, "admin")
    open_page(at, "Admin")
    assert "health" in api.names()
    text = table_text(at)
    assert "gemini_key_configured" in text and "True" in text and "faiss_vectors" in text
    assert "AIza" not in page_text(at)


def test_a_missing_gemini_key_is_called_out():
    api = FakeApi()
    api.health_body["gemini_key_configured"] = False
    at, _ = new_app(api)
    sign_in(at, "admin")
    open_page(at, "Admin")
    assert any("No Gemini key is configured" in w.value for w in at.warning)


def test_running_the_evaluation_shows_the_summary_table_and_passes_the_selected_modes():
    at, api = new_app()
    sign_in(at, "admin")
    open_page(at, "Admin")
    at.multiselect(key="eval-modes").set_value(["hybrid_rerank"]).run()
    at.button(key="eval-run").click().run()
    assert ("run_evaluation", ("hybrid_rerank",)) in api.calls and not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics == {"Questions": "54", "Access leaks": "0", "Seconds": "37.0"}
    frame = [f.value for f in at.dataframe][-1]
    assert list(frame["mode"]) == ["hybrid_rerank"] and frame["MRR"][0] == 0.977 and frame["recall@3"][0] == 0.989
    assert "optimistic" in page_text(at)


def test_evaluation_with_no_mode_selected_is_disabled():
    at, api = new_app()
    sign_in(at, "admin")
    open_page(at, "Admin")
    at.multiselect(key="eval-modes").set_value([]).run()
    assert at.button(key="eval-run").disabled and "run_evaluation" not in api.names()


def test_evaluation_errors_403_409_503_are_messages():
    for exc, expect in ((error(403, "forbidden"), "Your role is not allowed"), (error(409, "already_running"), "already running"),
                        (error(503, "server_busy", retry_after=5), "busy")):
        api = FakeApi()
        api.errors["run_evaluation"] = [exc]
        at, _ = new_app(api)
        sign_in(at, "admin")
        open_page(at, "Admin")
        at.button(key="eval-run").click().run()
        shown = [e.value for e in list(at.error) + list(at.warning)]
        assert not at.exception and any("The evaluation did not run" in s and expect in s for s in shown), shown


def test_reconcile_reports_a_clean_index_and_failures():
    at, api = new_app()
    sign_in(at, "admin")
    open_page(at, "Admin")
    at.button(key="reconcile-run").click().run()
    assert "reconcile" in api.names() and any("Expected 51 vectors, found 51" in s.value for s in at.success)
    api.errors["reconcile"] = [error(403, "forbidden")]
    at.button(key="reconcile-run").click().run()
    assert not at.exception and any("The check did not run" in e.value for e in at.error)


# ------------------------------------------------------------------------------------------------------ architecture rules
FORBIDDEN_PREFIXES = ("copilot.agents", "copilot.db", "copilot.retrieval", "copilot.ingestion", "copilot.memory", "copilot.models",
                      "copilot.api", "copilot.evaluation", "copilot.config", "sqlite3", "faiss", "google", "langgraph", "langchain",
                      "tavily", "sentence_transformers", "torch", "numpy", "requests", "tempfile", "subprocess")


def parse(path: pathlib.Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8"))


def imports_of(path: pathlib.Path) -> set[str]:
    found = set()
    for node in ast.walk(parse(path)):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found |= {f"{node.module}.{a.name}" for a in node.names}
    return found


def names_used(path: pathlib.Path) -> set[str]:
    return {n.id for n in ast.walk(parse(path)) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(parse(path)) if isinstance(n, ast.Attribute)}


def code_strings(path: pathlib.Path) -> list[str]:
    """String constants in the code, without docstrings (which may legitimately say what the module does NOT do)."""
    tree = parse(path)
    docstrings = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))
                  and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docstrings]


def test_the_ui_package_imports_no_backend_module_and_only_api_client_imports_httpx():
    files = sorted(SRC.rglob("*.py"))
    assert len(files) >= 12
    for path in files:
        names = imports_of(path)
        bad = {n for n in names if n.startswith(FORBIDDEN_PREFIXES)}
        assert not bad, f"{path} imports {bad}"
        if path.name != "api_client.py":
            assert not {n for n in names if n == "httpx" or n.startswith("httpx.")}, f"{path} uses httpx directly"


def test_the_ui_reads_no_env_file_no_keys_and_only_config_reads_the_environment():
    for path in sorted(SRC.rglob("*.py")):
        for text in code_strings(path):
            for needle in (".env", "GEMINI_API_KEY", "TAVILY_API_KEY", "GOOGLE_API_KEY", "dotenv"):
                assert needle not in text, f"{path} mentions {needle}"
        if path.name != "config.py":
            assert not {"environ", "getenv"} & names_used(path), f"{path} reads the environment"


def test_no_ui_module_prints_logs_writes_files_or_puts_anything_in_the_url_or_cookies():
    for path in sorted(SRC.rglob("*.py")):
        used, imported = names_used(path), imports_of(path)
        assert not {"print", "open", "write_text", "write_bytes", "query_params", "cookies", "set_query_params"} & used, path
        assert not {"tempfile", "pathlib", "shutil", "os", "subprocess"} & imported or path.name == "config.py", path
        if path.name != "api_client.py":
            assert "logging" not in imported and not {"logger", "getLogger"} & used, f"{path} logs"


def test_the_unsafe_html_switch_is_never_turned_on_anywhere():
    for path in sorted(SRC.rglob("*.py")) + [pathlib.Path("scripts/streamlit_app.py")]:
        assert "unsafe_allow_html" not in names_used(path) and not any(k.arg == "unsafe_allow_html" for k in ast.walk(parse(path)) if isinstance(k, ast.keyword)), path
