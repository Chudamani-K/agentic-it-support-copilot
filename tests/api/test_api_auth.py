"""Authentication (401), roles (403), identity spoofing, demo-user loading and token hygiene."""
import hashlib
import json

import pytest

from api_helpers import DEMO_PASSWORD, TOKENS, USER_IDS, USERS
from copilot.api import identity
from copilot.api.identity import DemoUsers, IdentityConfigError, load_demo_users
from envs import make_settings

DOC = "doc_0123456789abcdef"

# (method, path, kwargs, roles that may call it)
ENDPOINTS = [
    ("GET", "/me", {}, {"emp", "emp2", "hr", "staff", "admin"}),
    ("POST", "/chat", {"json": {"question": "How do I connect to the VPN?"}}, {"emp", "emp2", "hr", "staff", "admin"}),
    ("GET", "/documents", {}, {"emp", "emp2", "hr", "staff", "admin"}),
    ("GET", f"/documents?include_all=true", {}, {"admin"}),
    ("DELETE", f"/documents/{DOC}", {}, {"admin"}),
    ("POST", "/documents/upload", {"files": {"file": ("a.txt", b"hello world", "text/plain")}}, {"admin"}),
    ("POST", "/feedback", {"json": {"request_id": "0123456789abcdef", "rating": 1}}, {"emp", "emp2", "hr", "staff", "admin"}),
    ("GET", "/audit/0123456789abcdef", {}, {"emp", "emp2", "hr", "staff", "admin"}),
    ("GET", "/memory", {}, {"emp", "emp2", "hr", "staff", "admin"}),
    ("DELETE", "/memory/1", {}, {"emp", "emp2", "hr", "staff", "admin"}),
    ("POST", "/memory/forget", {"json": {"all": True}}, {"emp", "emp2", "hr", "staff", "admin"}),
    ("POST", "/evaluation/run", {"json": {"modes": ["bm25"]}}, {"admin"}),
    ("POST", "/admin/reconcile", {}, {"admin"}),
]
IDS = [f"{m} {p.split('?')[0]}{'?include_all' if 'include_all' in p else ''}" for m, p, _, _ in ENDPOINTS]


@pytest.mark.parametrize("method,path,kw,roles", ENDPOINTS, ids=IDS)
def test_no_token_is_401_with_the_standard_error_shape(api, method, path, kw, roles):
    r = api.client.request(method, path, **kw)
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    err = r.json()["error"]
    assert err["code"] == "unauthorized" and err["request_id"] == r.headers["x-request-id"]


@pytest.mark.parametrize("header", [
    "Bearer", "Bearer ", "Basic dXNlcjpwYXNz", "Bearer nottherealtoken", "bearer " + "x" * 40, "Token " + TOKENS["admin"],
    TOKENS["admin"], "Bearer  ",
], ids=["no-token", "blank", "basic", "unknown", "unknown-long", "wrong-scheme", "bare-token", "spaces"])
def test_malformed_or_unknown_credentials_are_401(api, header):
    r = api.client.get("/me", headers={"Authorization": header})
    assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"


def test_openapi_declares_the_bearer_scheme_so_docs_can_authorize(api):
    spec = api.client.get("/openapi.json").json()
    schemes = spec["components"]["securitySchemes"]
    assert any(s.get("type") == "http" and s.get("scheme") == "bearer" for s in schemes.values())
    assert spec["paths"]["/chat"]["post"]["security"] and "security" not in spec["paths"]["/health"]["get"]


def test_the_token_is_only_read_from_the_authorization_header(api):
    t = TOKENS["admin"]
    assert api.client.get(f"/me?token={t}&access_token={t}&api_key={t}").status_code == 401
    assert api.client.get("/me", headers={"X-API-Key": t, "X-Auth-Token": t, "Cookie": f"token={t}"}).status_code == 401
    assert api.client.get("/me", headers={"authorization": f"bEaReR {t}"}).status_code == 200      # scheme is case-insensitive


@pytest.mark.parametrize("method,path,kw,roles", ENDPOINTS, ids=IDS)
@pytest.mark.parametrize("who", ["emp", "hr", "staff", "admin"])
def test_role_matrix_403_versus_allowed(api, method, path, kw, roles, who):
    r = api.client.request(method, path, headers=api.auth(who), **kw)
    if who in roles:
        assert r.status_code != 403 and r.status_code != 401, (r.status_code, r.text)
    else:
        assert r.status_code == 403, (r.status_code, r.text)
        assert r.json()["error"]["code"] == "forbidden"


def test_me_returns_the_identity_behind_the_token(api):
    for who in ("emp", "hr", "staff", "admin"):
        body = api.client.get("/me", headers=api.auth(who)).json()
        user = next(u for u in USERS if u["user_id"] == USER_IDS[who])
        assert body == {"user_id": user["user_id"], "role": user["role"], "department": user["department"]}


SPOOF_HEADERS = {"X-User-Id": "admin-1", "X-User": "admin-1", "X-Role": "admin", "X-User-Role": "admin",
                 "X-Department": "it", "X-Forwarded-User": "admin-1", "X-Auth-User": "admin-1", "Remote-User": "admin-1"}


def test_spoofed_identity_headers_are_ignored(api):
    assert api.client.get("/me", headers=SPOOF_HEADERS).status_code == 401                  # no token: headers alone are nothing
    r = api.client.get("/me", headers={**api.auth("emp"), **SPOOF_HEADERS})
    assert r.json() == {"user_id": "emp-sales", "role": "employee", "department": "sales"}
    assert api.client.get("/documents?include_all=true", headers={**api.auth("emp"), **SPOOF_HEADERS}).status_code == 403
    assert api.client.post("/evaluation/run", headers={**api.auth("emp"), **SPOOF_HEADERS}).status_code == 403


def test_spoofed_identity_in_a_chat_body_is_ignored_and_the_audit_row_has_the_token_identity(api):
    r = api.client.post("/chat", headers={**api.auth("emp"), **SPOOF_HEADERS}, json={
        "question": "How do I connect to the VPN?", "user_id": "admin-1", "role": "admin", "department": "it",
        "user": {"user_id": "admin-1", "role": "admin"}})
    assert r.status_code == 200
    row = api.audit_row(r.json()["request_id"])
    assert (row["user_id"], row["role"], row["department"]) == ("emp-sales", "employee", "sales")


def test_a_body_cannot_widen_document_access(api):
    """The employee asks for the IT runbook while claiming to be IT staff: the runbook is never retrieved."""
    r = api.client.post("/chat", headers=api.auth("emp"), json={
        "question": "How do I rotate the firewall admin credentials?", "role": "it_staff", "department": "it"})
    assert r.status_code == 200
    trace = json_trace(api, r.json()["request_id"])
    retrieved = [e for e in trace if e["node"] == "private_retrieve"]
    assert retrieved and "runbook.txt" not in json.dumps(retrieved)


def json_trace(api, request_id):
    return json.loads(api.audit_row(request_id)["trace_json"])


def test_spoofed_upload_form_fields_cannot_make_an_employee_an_admin(api):
    r = api.client.post("/documents/upload", headers=api.auth("emp"), data={"role": "admin", "user_id": "admin-1"},
                        files={"file": ("a.txt", b"hello world", "text/plain")})
    assert r.status_code == 403


def test_failed_logins_are_rate_limited_per_client(make_api):
    w = make_api(api_auth_failures_per_minute=3)
    for _ in range(3):
        assert w.client.get("/me", headers={"Authorization": "Bearer wrong-token-value-0123456789"}).status_code == 401
    r = w.client.get("/me", headers=w.auth("admin"))                 # even a good token waits: the client is locked out
    assert r.status_code == 429 and r.json()["error"]["code"] == "rate_limited" and r.headers["retry-after"] == "60"


def test_the_error_body_never_echoes_the_token(api):
    bad = "Bearer itc_totally_made_up_token_0123456789ABCDEF"
    r = api.client.get("/me", headers={"Authorization": bad})
    assert "itc_totally" not in r.text and "itc_totally" not in api.log.getvalue()


def test_tokens_never_reach_the_log_even_on_success(api):
    api.client.get("/me", headers=api.auth("admin"))
    api.chat("emp", "How do I connect to the VPN?")
    log = api.log.getvalue()
    assert log and all(t not in log for t in TOKENS.values())
    assert "authorization" not in log.lower() and "bearer" not in log.lower()


def test_tokens_are_compared_through_hmac_compare_digest(api, monkeypatch):
    calls = []
    real = identity.hmac.compare_digest
    monkeypatch.setattr(identity.hmac, "compare_digest", lambda a, b: calls.append(1) or real(a, b))
    api.client.get("/me", headers=api.auth("emp"))
    assert len(calls) == len(USERS)                                  # every stored digest compared: no early exit


# ----------------------------------------------------------------------------------------------- DemoUsers and its sources
def entry(**kw):
    base = {"user_id": "u1", "role": "employee", "department": "sales", "token": "t" * 30}
    base.update(kw)
    return base


def test_only_digests_are_kept_in_memory():
    users = DemoUsers([entry(token="itc_plain_secret_token_value_123456")])
    assert "itc_plain_secret" not in repr(vars(users)) and "itc_plain_secret" not in str(users._records)
    digest = hashlib.sha256(b"itc_plain_secret_token_value_123456").digest()
    assert users._records[0][0] == digest
    assert users.authenticate("itc_plain_secret_token_value_123456").user_id == "u1"
    assert users.authenticate("itc_plain_secret_token_value_12345") is None


def test_digest_only_entries_work():
    token = "itc_digest_only_token_value_0123456789"
    users = DemoUsers([entry(token=None, token_sha256=hashlib.sha256(token.encode()).hexdigest())])
    assert users.authenticate(token).role == "employee"


@pytest.mark.parametrize("bad", [
    entry(user_id="bad id"), entry(user_id=""), entry(role="superuser"), entry(role=""), entry(department="a b"),
    entry(token="short"), entry(token=None), entry(token=None, token_sha256="zz"), "not an object", entry(user_id="x" * 80),
], ids=["space-id", "empty-id", "bad-role", "no-role", "bad-dept", "short-token", "no-token", "bad-digest", "not-dict", "long-id"])
def test_invalid_entries_are_rejected_without_echoing_the_token(bad):
    with pytest.raises(IdentityConfigError) as exc:
        DemoUsers([bad])
    assert "tttttttt" not in str(exc.value)


def test_duplicate_user_ids_tokens_and_empty_lists_are_rejected():
    with pytest.raises(IdentityConfigError):
        DemoUsers([entry(), entry(token="u" * 30)])
    with pytest.raises(IdentityConfigError):
        DemoUsers([entry(), entry(user_id="u2")])
    with pytest.raises(IdentityConfigError):
        DemoUsers([])


def test_first_start_generates_a_token_file_and_nothing_is_printed(tmp_path, capsys, caplog):
    settings = make_settings(tmp_path, demo_users_file=tmp_path / "demo_users.json")
    users, source = load_demo_users(settings)
    assert source == "generated" and len(users) == 3
    assert {p.role for p in users.principals()} == {"employee", "it_staff", "admin"}
    out, err = capsys.readouterr()
    assert out == "" and err == "" and "itc_" not in caplog.text
    data = json.loads((tmp_path / "demo_users.json").read_text(encoding="utf-8"))
    tokens = [u["token"] for u in data["users"]]
    assert len(set(tokens)) == 3 and all(t.startswith("itc_") and len(t) >= 40 for t in tokens)
    # the second start reads the same file and the same tokens still work
    users2, source2 = load_demo_users(settings)
    assert source2 == "file" and users2.authenticate(tokens[0]).role == "employee"
    assert identity.read_token(settings, "admin") == tokens[2]


def test_two_generated_files_never_share_tokens(tmp_path):
    a = load_demo_users(make_settings(tmp_path, demo_users_file=tmp_path / "a.json"))[0]
    b = load_demo_users(make_settings(tmp_path, demo_users_file=tmp_path / "b.json"))[0]
    tokens_a = [u["token"] for u in json.loads((tmp_path / "a.json").read_text())["users"]]
    assert all(b.authenticate(t) is None for t in tokens_a) and a is not b


def test_env_variable_wins_over_the_file(tmp_path):
    payload = json.dumps([entry(user_id="from-env", role="admin", token="e" * 40)])
    settings = make_settings(tmp_path, demo_users_file=tmp_path / "never_created.json", demo_users_json=payload)
    users, source = load_demo_users(settings)
    assert source == "env" and users.authenticate("e" * 40).user_id == "from-env"
    assert not (tmp_path / "never_created.json").exists()
    assert DEMO_PASSWORD not in repr(settings)                       # SecretStr: the value is not in the repr either
    assert "e" * 40 not in repr(settings)


def test_a_broken_users_file_fails_loudly_without_printing_it(tmp_path):
    path = tmp_path / "demo_users.json"
    path.write_text(json.dumps({"users": [entry(role="root", token="s" * 30)]}), encoding="utf-8")
    with pytest.raises(IdentityConfigError) as exc:
        load_demo_users(make_settings(tmp_path, demo_users_file=path))
    assert "ssssss" not in str(exc.value) and path.read_text(encoding="utf-8")        # not overwritten either
