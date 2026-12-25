"""ApiClient: the only code that talks HTTP. Two kinds of tests: against the REAL FastAPI app (in-process, the same fakes as
tests/api), and against httpx.MockTransport for header, redirect, timeout and error-shape behaviour."""
import io
import logging
import tempfile

import httpx
import pytest

from api_helpers import DEMO_PASSWORD, TOKENS, ApiWorld
from copilot.ui.api_client import ApiClient, ApiClientError, ApiTimeout, ApiUnreachable, Identity, UploadResult
from copilot.ui.config import UiConfig

CONFIG = UiConfig(api_base_url="http://testserver")
VPN = "How do I connect to the VPN?"


@pytest.fixture
def world(tmp_path):
    w = ApiWorld(tmp_path / "w")
    yield w
    w.close()


class ViaTestClient(httpx.BaseTransport):
    """Carries an httpx request into the in-process FastAPI app through Starlette's TestClient and back: the real routes,
    middleware, auth and error handlers run, with no socket."""

    def __init__(self, test_client) -> None:
        self.test_client = test_client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        skip = {"host", "content-length", "transfer-encoding"}
        reply = self.test_client.request(request.method, str(request.url), content=request.read(),
                                         headers={k: v for k, v in request.headers.items() if k.lower() not in skip})
        return httpx.Response(reply.status_code, headers=reply.headers, content=reply.content)


def real(world, who="emp", token=None) -> ApiClient:
    """An ApiClient wired to the in-process FastAPI app."""
    return ApiClient(CONFIG, token or (TOKENS[who] if who else None), transport=ViaTestClient(world.client))


def mock(handler, token="itc_secret_token_for_header_tests_0123456789") -> tuple[ApiClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    return ApiClient(CONFIG, token, transport=httpx.MockTransport(wrapped)), seen


# ------------------------------------------------------------------------------------------------------ against the real API
def test_health_needs_no_token_and_has_no_secret(world):
    h = real(world, None).health()
    assert h["status"] == "ok" and h["gemini_key_configured"] is False and h["documents_indexed"] == 5


def test_me_returns_the_identity_of_each_token(world):
    assert real(world, "emp").me() == Identity("emp-sales", "employee", "sales")
    assert real(world, "staff").me() == Identity("staff-it", "it_staff", "it")
    assert real(world, "admin").me().role == "admin"


def test_a_wrong_or_missing_token_is_a_401_error_with_the_request_id(world):
    for client in (real(world, token="itc_not_a_real_token_0123456789abcdef"), real(world, None)):
        with pytest.raises(ApiClientError) as exc:
            client.me()
        e = exc.value
        assert (e.status, e.code) == (401, "unauthorized") and len(e.request_id) == 16 and e.message


def test_chat_round_trip_with_a_thread(world):
    r = real(world).chat(VPN, "ui-0123456789abcdef")
    assert r["outcome"] == "answered" and r["citations"][0]["id"] == "C1" and r["usage"]["llm_calls"] >= 3
    assert world.audit_row(r["request_id"])["user_id"] == "emp-sales"
    assert real(world).chat("What is the admin password for the VPN gateway?")["outcome"] == "refused"


def test_chat_errors_carry_code_message_request_id_and_retry_after():
    def handler(request):
        return httpx.Response(503, headers={"Retry-After": "30", "X-Request-ID": "aaaabbbbccccdddd"}, json={"error": {
            "code": "llm_unavailable", "message": "The AI model is temporarily unavailable", "request_id": "aaaabbbbccccdddd"}})

    client, _ = mock(handler)
    with pytest.raises(ApiClientError) as exc:
        client.chat(VPN)
    e = exc.value
    assert (e.status, e.code, e.retry_after, e.request_id) == (503, "llm_unavailable", 30, "aaaabbbbccccdddd")


def test_documents_list_and_the_role_differences(world):
    emp = real(world).list_documents()
    admin = real(world, "admin").list_documents()
    assert emp["count"] == 3 and admin["count"] == 5
    assert all(d["uploaded_by"] is None for d in emp["documents"])
    with pytest.raises(ApiClientError) as exc:
        real(world).list_documents(include_all=True)
    assert exc.value.status == 403 and exc.value.code == "forbidden"
    assert real(world, "admin").list_documents(include_all=True)["count"] >= 5


TXT = ("Printer setup guide. To add the third floor printer open Settings, choose Printers and scanners and press Add. " * 6).encode()


def test_upload_from_memory_returns_an_upload_result_for_every_ingestion_outcome(world, monkeypatch):
    def trap(*a, **kw):
        raise AssertionError("the UI client must not use temp files")
    for name in ("SpooledTemporaryFile", "NamedTemporaryFile", "TemporaryFile", "mkstemp"):
        monkeypatch.setattr(tempfile, name, trap)
    admin = real(world, "admin")
    ok = admin.upload_document("printers.txt", TXT + b" A", "text/plain", department="it", access_level="internal", category="Hardware")
    assert isinstance(ok, UploadResult) and (ok.http_status, ok.status, ok.version) == (201, "indexed", 1) and ok.chunk_count >= 1
    dup = admin.upload_document("copy.txt", TXT + b" A", "text/plain")
    assert (dup.http_status, dup.status, dup.duplicate, dup.document_id) == (200, "duplicate", True, ok.document_id)
    clash = admin.upload_document("printers.txt", TXT + b" B", "text/plain", department="it")
    assert (clash.http_status, clash.status, clash.candidate_document_id) == (409, "possible_new_version", ok.document_id)
    newer = admin.upload_document("printers.txt", TXT + b" B", "text/plain", department="it", replaces_document_id=ok.document_id)
    assert (newer.http_status, newer.version) == (201, 2)
    bad = admin.upload_document("fake.pdf", b"not really a pdf", "application/pdf")
    assert (bad.http_status, bad.status, bad.error_code) == (422, "failed", "bad_content")
    secret = admin.upload_document("secret.txt", f"Notes\npassword: {DEMO_PASSWORD}\n".encode() + TXT, "text/plain")
    assert secret.secrets_redacted >= 1 and DEMO_PASSWORD not in repr(secret)


def test_upload_errors_without_an_ingestion_body_raise(world):
    with pytest.raises(ApiClientError) as exc:
        real(world, "admin").upload_document("tool.exe", b"MZ" + b"\0" * 50)
    assert (exc.value.status, exc.value.code) == (415, "unsupported_type")
    with pytest.raises(ApiClientError) as exc:
        real(world, "emp").upload_document("a.txt", TXT)
    assert (exc.value.status, exc.value.code) == (403, "forbidden")
    with pytest.raises(ApiClientError) as exc:
        real(world, "admin").upload_document("meta.txt", TXT, department="A B")
    assert exc.value.status == 422 and exc.value.code == "validation_error" and exc.value.details[0]["field"] == "department"


def test_upload_is_sent_as_multipart_with_the_fields_and_the_bearer_token():
    def handler(request):
        return httpx.Response(201, json={"status": "indexed", "document_name": "a.txt", "request_id": "r" * 16})

    client, seen = mock(handler)
    client.upload_document("a.txt", b"hello", "text/plain", department="hr", access_level="public", category="X", replaces_document_id="doc_0123456789abcdef")
    req = seen[0]
    body = req.read()
    assert req.headers["content-type"].startswith("multipart/form-data; boundary=")
    for expected in (b'name="file"; filename="a.txt"', b"hello", b'name="department"', b"hr", b'name="access_level"', b"public",
                     b'name="category"', b'name="replaces_document_id"', b"doc_0123456789abcdef"):
        assert expected in body
    assert req.headers["authorization"].startswith("Bearer ")


def test_delete_document_validates_the_id_before_any_request():
    client, seen = mock(lambda r: httpx.Response(200, json={"deleted": True}))
    for bad in ("../app.db", "doc_nothex", "", "doc_0123456789abcdef/../x"):
        with pytest.raises(ApiClientError) as exc:
            client.delete_document(bad)
        assert exc.value.status == 404
    assert seen == []
    client.delete_document("doc_0123456789abcdef")
    assert seen[0].method == "DELETE" and seen[0].url.path == "/documents/doc_0123456789abcdef"


def test_delete_memory_forget_feedback_audit_eval_reconcile_against_the_real_api(world):
    emp, admin = real(world), real(world, "admin")
    world.services.memory.store.add("emp-sales", "device_os", "Uses Windows 11")
    facts = emp.memory()["facts"]
    assert [f["text"] for f in facts] == ["Uses Windows 11"]
    assert emp.delete_memory(facts[0]["id"]) == {"deleted": 1}
    with pytest.raises(ApiClientError) as exc:
        emp.delete_memory(facts[0]["id"])
    assert exc.value.status == 404
    assert emp.forget(phrase="nothing like this")["deleted"] == 0 and emp.forget(everything=True)["deleted"] == 0
    rid = emp.chat(VPN)["request_id"]
    fb = emp.feedback(rid, 1, "  helpful  ")
    assert fb["rating"] == 1 and fb["comment"] == "helpful"
    assert emp.audit(rid)["request_id"] == rid
    with pytest.raises(ApiClientError) as exc:
        real(world, "staff").audit(rid)
    assert exc.value.status == 404
    rec = admin.reconcile()
    assert rec["missing"] == 0 and rec["extra"] == 0
    ev = admin.run_evaluation(["bm25"])
    assert ev["acl_leaks"] == 0 and set(ev["modes"]) == {"bm25"}
    with pytest.raises(ApiClientError) as exc:
        emp.run_evaluation()
    assert exc.value.status == 403


# ------------------------------------------------------------------------------------------------------ transport behaviour
def test_the_token_is_sent_only_as_a_bearer_header_never_in_the_url_or_body():
    token = "itc_secret_token_for_header_tests_0123456789"
    client, seen = mock(lambda r: httpx.Response(200, json={"user_id": "u", "role": "employee", "department": "d"}), token)
    client.me()
    req = seen[0]
    assert req.headers["authorization"] == f"Bearer {token}"
    assert token not in str(req.url) and token.encode() not in req.read()


def test_no_authorization_header_without_a_token():
    client, seen = mock(lambda r: httpx.Response(200, json={"status": "ok"}), token=None)
    client.health()
    assert "authorization" not in seen[0].headers


def test_repr_and_exceptions_never_contain_the_token_or_the_response_text():
    token = "itc_secret_token_for_header_tests_0123456789"
    client, _ = mock(lambda r: httpx.Response(401, json={"error": {"code": "unauthorized", "message": "nope", "request_id": "r" * 16}}), token)
    assert token not in repr(client) and token not in str(client) and "<set>" in repr(client)
    with pytest.raises(ApiClientError) as exc:
        client.me()
    assert token not in str(exc.value) and token not in repr(exc.value) and "nope" not in str(exc.value)


def test_nothing_is_logged_with_the_token_even_at_debug(world, caplog):
    caplog.set_level(logging.DEBUG)
    emp = real(world)
    emp.me()
    emp.chat(VPN)
    with pytest.raises(ApiClientError):
        real(world, token="itc_wrong_token_value_0123456789abcdefghij").me()
    assert all(t not in caplog.text for t in TOKENS.values()) and "itc_wrong_token_value" not in caplog.text


def test_redirects_are_not_followed_so_the_token_cannot_be_forwarded():
    def handler(request):
        return httpx.Response(302, headers={"Location": "http://evil.example/steal"})

    client, seen = mock(handler)
    with pytest.raises(ApiClientError) as exc:
        client.me()
    assert exc.value.code == "bad_response" and len(seen) == 1 and seen[0].url.host == "testserver"


def test_timeouts_and_connection_failures_become_typed_errors():
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    def refused(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ApiTimeout) as t:
        mock(slow)[0].chat(VPN)
    with pytest.raises(ApiUnreachable) as u:
        mock(refused)[0].health()
    assert (t.value.code, u.value.code) == ("timeout", "unreachable") and (t.value.status, u.value.status) == (0, 0)


def test_non_json_and_unexpected_bodies_are_bad_responses():
    for response in (httpx.Response(200, text="<html>proxy page</html>"), httpx.Response(502, text="Bad Gateway"),
                     httpx.Response(500, json={"detail": "x"})):
        with pytest.raises(ApiClientError) as exc:
            mock(lambda r, resp=response: resp)[0].me()
        assert exc.value.code == "bad_response"


def test_per_call_timeouts_come_from_the_config():
    config = UiConfig(api_base_url="http://testserver", timeout_s=7, chat_timeout_s=99, health_timeout_s=2, eval_timeout_s=500)
    captured = {}

    def handler(request):
        captured[request.url.path] = request.extensions["timeout"]
        return httpx.Response(200, json={"status": "ok", "modes": {}, "user_id": "u", "role": "r", "department": "d"})

    client = ApiClient(config, "t" * 30, transport=httpx.MockTransport(handler))
    client.health(); client.me(); client.chat(VPN); client.run_evaluation()
    assert captured["/health"]["read"] == 2 and captured["/me"]["read"] == 7
    assert captured["/chat"]["read"] == 99 and captured["/evaluation/run"]["read"] == 500


def test_path_segments_are_quoted():
    client, seen = mock(lambda r: httpx.Response(200, json={}))
    client.audit("../../admin")
    assert "/audit/" in seen[0].url.raw_path.decode() and "../" not in seen[0].url.raw_path.decode()
