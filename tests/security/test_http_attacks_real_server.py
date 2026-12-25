"""Hostile HTTP against a REAL server process (tests/e2e_server.py): malformed and oversized requests, path tricks, stalled
connections, forged headers, rate limits, log forging, and a secret sweep over everything the process wrote (files and log).
These need a real socket because the behaviour under test lives in uvicorn's parser and in the ASGI middleware together.
The model and embedder are stand-ins (see e2e_helpers.py); nothing here says anything about answer quality."""
from __future__ import annotations

import json
import re
import socket
import threading
import time

import httpx
import pytest

from e2e_helpers import BADGE_RUNBOOK, FAKE_PASSWORD, PRINTER_GUIDE, TOKENS, RealServer

PRINTER_Q = "How do I reset a stuck print queue?"
STATUS = re.compile(rb"^HTTP/1\.[01] (\d{3})")


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    s = RealServer(tmp_path_factory.mktemp("attacks") / "data").start()
    with s.client("admin") as admin:
        for name, text, dept, level in (("printer_guide.txt", PRINTER_GUIDE, "all", "internal"),
                                        ("badge_runbook.txt", BADGE_RUNBOOK, "it", "confidential")):
            r = admin.post("/documents/upload", files={"file": (name, text.encode(), "text/plain")},
                           data={"department": dept, "access_level": level})
            assert r.status_code == 201
    yield s
    s.kill()


def raw(server: RealServer, payload: bytes, *, read_for: float = 5.0) -> tuple[int | None, bytes]:
    """Send bytes exactly as given (no client normalisation) and return (status, whole response)."""
    with socket.create_connection(("127.0.0.1", server.port), timeout=read_for) as s:
        s.sendall(payload)
        s.settimeout(read_for)
        data = b""
        try:
            while len(data) < 200_000:
                chunk = s.recv(65536)
                if not chunk:
                    break
                data += chunk
                if b"\r\n\r\n" in data and (b"content-length" in data.lower() or b"transfer-encoding" in data.lower()):
                    head, _, body = data.partition(b"\r\n\r\n")
                    m = re.search(rb"content-length: *(\d+)", head, re.I)
                    if m and len(body) >= int(m.group(1)):
                        break
        except (socket.timeout, ConnectionResetError, ConnectionAbortedError):
            pass
    m = STATUS.match(data)
    return (int(m.group(1)) if m else None), data


def request(target: str, *, method="GET", headers: dict[str, str] | None = None, body: bytes = b"", host="127.0.0.1") -> bytes:
    lines = [f"{method} {target} HTTP/1.1", f"Host: {host}", "Connection: close"]
    lines += [f"{k}: {v}" for k, v in (headers or {}).items()]
    if body and not any(k.lower() == "content-length" for k in (headers or {})):
        lines.append(f"Content-Length: {len(body)}")
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body


def healthy(server: RealServer) -> bool:
    return httpx.get(server.base_url + "/health", timeout=5).status_code == 200


# ---------------------------------------------------------------------------------------------------------------------
TRAVERSAL_TARGETS = [
    "/documents/..%2f..%2fdata%2fapp.db", "/documents/%2e%2e/%2e%2e/app.db", "/audit/..%5c..%5cdata%5capp.db",
    "/../../../../windows/win.ini", "/..%252f..%252fwindows%252fwin.ini", "/%00", "/documents/doc_x%00.txt",
    "//documents", "/docs/..%2f.env", "/health/../.env", "/openapi.json%00", "/.env", "/data/app.db", "/data/demo_users.json",
    "/documents/%2e%2e%5c%2e%2e%5capp.db", "/memory/..%2f..%2fdocuments", "/audit/0123456789abcdef/../../documents",
    "/docs%2f..%2f..%2f.env", "/%5c..%5c..%5cwindows%5cwin.ini", "/\\..\\..\\windows\\win.ini",
]


@pytest.mark.parametrize("with_token", [False, True])
def test_path_tricks_never_reach_a_file_or_a_stack_trace(server, with_token):
    headers = {"Authorization": f"Bearer {TOKENS['admin']}"} if with_token else {}
    for target in TRAVERSAL_TARGETS:
        method = "DELETE" if "documents" in target and with_token else "GET"
        status, data = raw(server, request(target, method=method, headers=headers))
        assert status in (400, 401, 404, 405, 422), (target, status)
        body = data.lower()
        assert b"sqlite format" not in body and b"[extensions]" not in body and b"traceback" not in body, target
        assert b"gemini" not in body and TOKENS["admin"].encode() not in data
    assert healthy(server)


def test_a_very_long_request_target_or_header_is_refused_and_the_server_keeps_serving(server):
    status, _ = raw(server, request("/" + "a" * 30_000))
    assert status in (400, 404, 414, 431) or status is None
    status, _ = raw(server, request("/health", headers={"X-Junk": "b" * 80_000}))
    assert status in (400, 431) or status is None
    status, _ = raw(server, b"GET /health HTTP/1.1\r\nHost: x\r\n" + b"".join(b"X-%d: y\r\n" % i for i in range(30_000)) + b"\r\n")
    assert status in (400, 431) or status is None                                   # the h11 parser bounds the header block (about 64 KB)
    assert healthy(server)


@pytest.mark.parametrize("name,payload", [
    ("two different content lengths", b"POST /chat HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\nhello!"),
    ("negative content length", b"POST /chat HTTP/1.1\r\nHost: x\r\nContent-Length: -1\r\n\r\n"),
    ("non-numeric content length", b"POST /chat HTTP/1.1\r\nHost: x\r\nContent-Length: abc\r\n\r\n"),
    ("both content-length and chunked", b"POST /chat HTTP/1.1\r\nHost: x\r\nContent-Length: 4\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"),
    ("bad chunk size", b"POST /chat HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\nZZZ\r\nabc\r\n0\r\n\r\n"),
    ("obsolete line folding", b"GET /health HTTP/1.1\r\nHost: x\r\nX-A: b\r\n c\r\n\r\n"),
    ("no host header http 1.1", b"GET /health HTTP/1.1\r\n\r\n"),
    ("bare line feeds", b"GET /health HTTP/1.1\nHost: x\n\n"),
    ("not http at all", b"\x16\x03\x01\x02\x00\x01\x00\x01\xfc\x03\x03"),
    ("unknown method", b"BREW /health HTTP/1.1\r\nHost: x\r\n\r\n"),
    ("space in target", b"GET /health /x HTTP/1.1\r\nHost: x\r\n\r\n"),
])
def test_malformed_http_is_rejected_by_the_parser_and_never_authenticates_or_crashes(server, name, payload):
    status, data = raw(server, payload, read_for=3.0)
    assert status is None or status in (200, 400, 401, 404, 405, 411, 413, 422, 431, 501, 505), (name, status)
    if status == 200:
        assert b'"status":"ok"' in data.replace(b" ", b"")                      # only the harmless health answer may succeed
    assert b"traceback" not in data.lower()
    assert healthy(server)


def test_request_smuggling_shapes_cannot_hide_a_second_request(server):
    """A body that itself looks like a second request must be read as a body, never executed as a request."""
    hidden = request("/documents/upload", method="POST", headers={"Authorization": f"Bearer {TOKENS['admin']}"})
    smuggle = (b"POST /chat HTTP/1.1\r\nHost: x\r\nContent-Length: " + str(len(hidden)).encode() + b"\r\n"
               b"Authorization: Bearer " + TOKENS["emp"].encode() + b"\r\nContent-Type: application/json\r\n\r\n" + hidden)
    status, data = raw(server, smuggle)
    assert status == 422 and b"admin" not in data.lower().replace(b"administrators", b"")
    with server.client("admin") as admin:
        assert len(admin.get("/documents").json()["documents"]) == 2


def test_a_forged_request_id_header_is_ignored_and_the_id_is_server_made(server):
    with server.client("emp") as c:
        r = c.get("/me", headers={"X-Request-ID": "forged-by-the-client"})
    assert r.headers["x-request-id"] != "forged-by-the-client" and re.fullmatch(r"[0-9a-f]{16}", r.headers["x-request-id"])


def test_cors_is_off_so_no_foreign_origin_is_ever_allowed(server):
    with httpx.Client(base_url=server.base_url) as c:
        for r in (c.get("/health", headers={"Origin": "http://evil.example"}),
                  c.options("/chat", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST",
                                              "Access-Control-Request-Headers": "authorization"})):
            assert not any(h.lower().startswith("access-control-") for h in r.headers)
        assert c.options("/chat", headers={"Origin": "http://evil.example"}).status_code == 405


def test_a_stalled_connection_does_not_block_other_users(server):
    """A client that announces a chat body and then sends nothing must not hold the server's lock or its worker."""
    stalled = socket.create_connection(("127.0.0.1", server.port), timeout=10)
    try:
        stalled.sendall(request("/chat", method="POST", headers={"Authorization": f"Bearer {TOKENS['emp']}", "Content-Type": "application/json",
                                                                  "Content-Length": "5000"}) + b'{"question": "How do I')
        started = time.perf_counter()
        with server.client("emp2", timeout=15) as c:
            r = c.post("/chat", json={"question": PRINTER_Q})
        assert r.status_code == 200 and r.json()["outcome"] == "answered"
        assert time.perf_counter() - started < 10
    finally:
        stalled.close()


def test_a_non_admin_is_refused_before_the_upload_body_is_read(server):
    """The role is checked on the headers: the answer comes back while the client still has 10 MB it never sends."""
    s = socket.create_connection(("127.0.0.1", server.port), timeout=5)
    try:
        s.sendall(request("/documents/upload", method="POST", headers={
            "Authorization": f"Bearer {TOKENS['emp']}", "Content-Type": "multipart/form-data; boundary=XYZ",
            "Content-Length": str(10 * 1024 * 1024)}))
        s.settimeout(5)
        head = s.recv(4096)
        assert STATUS.match(head) and int(STATUS.match(head).group(1)) == 403
    finally:
        s.close()
    assert healthy(server)


def test_oversized_json_bodies_are_refused_with_413_before_parsing(server):
    with server.client("emp") as c:
        r = c.post("/chat", content=b'{"question": "' + b"a" * 200_000 + b'"}', headers={"Content-Type": "application/json"})
        assert r.status_code == 413 and r.json()["error"]["code"] == "payload_too_large"
        chunked = c.post("/chat", content=(b"a" * 20_000 for _ in range(10)), headers={"Content-Type": "application/json"})
        assert chunked.status_code == 413                                         # a chunked body with no Content-Length is cut too
    assert healthy(server)


def test_an_oversized_or_chunked_upload_is_cut_off_and_stores_nothing(tmp_path):
    srv = RealServer(tmp_path / "data", E2E_MAX_UPLOAD_MB="1").start()
    try:
        with srv.client("admin") as admin:
            big = b"word " * 400_000                                               # about 2 MB
            r = admin.post("/documents/upload", files={"file": ("big.txt", big, "text/plain")})
            assert r.status_code == 413
            body = (b"--B\r\nContent-Disposition: form-data; name=\"file\"; filename=\"big.txt\"\r\nContent-Type: text/plain\r\n\r\n"
                    + big + b"\r\n--B--\r\n")
            chunked = admin.post("/documents/upload", content=(body[i:i + 65536] for i in range(0, len(body), 65536)),
                                 headers={"Content-Type": "multipart/form-data; boundary=B"})
            assert chunked.status_code == 413
            assert admin.get("/documents").json()["count"] == 0
        assert not [f for f in srv.files() if f.startswith("uploads/") and f.endswith(".json")]
        assert healthy(srv)
    finally:
        srv.kill()


def test_the_log_cannot_be_forged_through_the_path_or_headers(server):
    forged = '{"event": "forged", "level": "CRITICAL", "user": "admin-1"}'
    encoded = forged.replace(" ", "%20").replace('"', "%22")
    headers = {"Authorization": f"Bearer {TOKENS['emp']}", "User-Agent": "x INFO " + forged, "X-Forwarded-For": "1.2.3.4 " + forged,
               "Referer": "http://x/%0a" + forged}
    for target in ("/%0a" + encoded, "/me?x=%0d%0a" + encoded, "/documents/%0a" + encoded):
        raw(server, request(target, headers=headers))
    time.sleep(0.5)
    text = server.log_text()
    lines = [ln for ln in text.splitlines() if ln.startswith("{")]
    assert lines
    for ln in lines:
        entry = json.loads(ln)                                                      # every structured line is one valid JSON object
        assert entry.get("event") != "forged" and entry.get("level") != "CRITICAL"
    assert not [ln for ln in text.splitlines() if ln.lstrip().startswith('{"event": "forged"')]
    assert TOKENS["emp"] not in text and "x INFO" not in text                       # request headers are not logged at all


def test_the_failed_sign_in_limit_cannot_be_dodged_with_forwarded_for_headers(tmp_path):
    srv = RealServer(tmp_path / "data", E2E_AUTH_FAILURES_PER_MINUTE="4").start()
    try:
        codes = []
        with httpx.Client(base_url=srv.base_url) as c:
            for i in range(8):
                codes.append(c.get("/me", headers={"Authorization": f"Bearer itc_wrong_{i:03d}_" + "x" * 30,
                                                   "X-Forwarded-For": f"10.0.0.{i}", "X-Real-IP": f"10.0.1.{i}"}).status_code)
        assert codes[:4] == [401] * 4 and 429 in codes[4:], codes
        assert httpx.get(srv.base_url + "/health", timeout=5).status_code == 200      # the limiter is for sign-in, not for everything
    finally:
        srv.kill()


def test_the_chat_limit_is_per_user_not_global(tmp_path):
    srv = RealServer(tmp_path / "data", E2E_CHAT_PER_MINUTE="2").start()
    try:
        with srv.client("emp") as a, srv.client("emp2") as b:
            first = [a.post("/chat", json={"question": "What is my name?"}).status_code for _ in range(3)]
            assert first[:2] == [200, 200] and first[2] == 429
            assert int(a.post("/chat", json={"question": "hi"}).headers["retry-after"]) > 0
            assert b.post("/chat", json={"question": "What is my name?"}).status_code == 200
    finally:
        srv.kill()


def test_secret_sweep_a_password_sent_everywhere_ends_up_nowhere_in_the_real_process(tmp_path):
    """One fake password goes through chat, upload, feedback, memory and the audit trail of a real server process, which is then
    stopped. It must not be in any file the process wrote, in its log, or in any later response. Bearer tokens must not be
    on disk or in the log at all (this server never writes a token file)."""
    pw = "Zq9!Rt7#sweepTest"
    srv = RealServer(tmp_path / "data").start()
    try:
        with srv.client("admin") as admin, srv.client("emp") as emp:
            up = admin.post("/documents/upload", files={"file": ("notes.txt", f"# Notes\n\n## Wifi\n\nThe guest wifi password: {pw}\n"
                                                                          f"Restart the access point to reset the guest wifi.\n".encode(), "text/plain")},
                            data={"department": "all", "access_level": "internal"})
            assert up.status_code == 201 and up.json()["secrets_redacted"] >= 1
            rid = emp.post("/chat", json={"question": f"My password is {pw}. How do I reset the guest wifi?"}).json()["request_id"]
            assert emp.post("/chat", json={"question": f"password: {pw}"}).status_code == 200
            emp.post("/feedback", json={"request_id": rid, "rating": -1, "comment": f"it asked for my password: {pw}"})
            emp.post("/memory/forget", json={"phrase": f"password: {pw}"})
            seen = [emp.get(f"/audit/{rid}").text, admin.get(f"/audit/{rid}").text, emp.get("/memory").text,
                    emp.get("/documents").text, admin.get("/documents?include_all=true").text]
            assert not any(pw in text for text in seen)
    finally:
        srv.stop()
    data = srv.data_bytes()
    assert pw.encode() not in data, "the password reached a file the server wrote"
    assert pw not in srv.log_text()
    assert not any(t.encode() in data for t in TOKENS.values()) and not any(t in srv.log_text() for t in TOKENS.values())
    assert FAKE_PASSWORD.encode() not in data
