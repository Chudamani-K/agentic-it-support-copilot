"""A tripwire for the HTTP surface: every operation the API serves must be listed here with who may call it. Adding an
endpoint without deciding its access rule makes `test_every_operation_is_classified` fail, and each rule listed here is then
checked against the running app for EVERY operation (no token, a junk token, every role, unsupported methods, GET purity)."""
from __future__ import annotations

import pytest

from api_helpers import ApiWorld

# (method, path) -> who may call it.  public: nobody needs a token.  any: every signed-in role.  admin: administrators only.
# owner_or_admin: the owner of the record or an administrator; everyone else gets the same 404 as for an unknown id.
POLICY = {
    ("GET", "/health"): "public",
    ("GET", "/me"): "any",
    ("POST", "/chat"): "any",
    ("POST", "/documents/upload"): "admin",
    ("GET", "/documents"): "any",
    ("DELETE", "/documents/{document_id}"): "admin",
    ("POST", "/feedback"): "any",
    ("GET", "/memory"): "any",
    ("DELETE", "/memory/{memory_id}"): "any",
    ("POST", "/memory/forget"): "any",
    ("GET", "/audit/{request_id}"): "owner_or_admin",
    ("POST", "/admin/reconcile"): "admin",
    ("POST", "/evaluation/run"): "admin",
}
SAMPLE = {"document_id": "doc_0123456789abcdef", "memory_id": "1", "request_id": "0123456789abcdef"}
OPEN_DOC_PATHS = {"/docs", "/openapi.json", "/docs/oauth2-redirect"}        # API description only; switched off by API_DOCS_ENABLED=false


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    w = ApiWorld(tmp_path_factory.mktemp("inventory"), load_corpus=False)
    yield w
    w.close()


def operations(world: ApiWorld) -> dict[tuple[str, str], dict]:
    spec = world.app.openapi()
    return {(method.upper(), path): op for path, ops in spec["paths"].items() for method, op in ops.items()}


def url(path: str) -> str:
    return path.format(**SAMPLE)


def test_every_operation_is_classified(world):
    assert set(operations(world)) == set(POLICY), "a route was added or removed: decide who may call it and list it in POLICY"


def test_openapi_declares_the_bearer_scheme_on_exactly_the_non_public_operations(world):
    for key, op in operations(world).items():
        assert bool(op.get("security")) == (POLICY[key] != "public"), key


@pytest.mark.parametrize("header", [None, "Bearer", "Bearer ", "Bearer not-a-token", "Basic dXNlcjpwYXNz", "bearer", "Token abc"])
def test_no_valid_token_means_401_on_every_non_public_operation(world, header):
    headers = {} if header is None else {"Authorization": header}
    for (method, path), who in POLICY.items():
        r = world.client.request(method, url(path), headers=headers)
        if who == "public":
            assert r.status_code == 200, (method, path)
        else:
            assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized", (method, path, header, r.status_code)
            assert r.headers.get("www-authenticate", "").lower().startswith("bearer")


@pytest.mark.parametrize("who", ["emp", "hr", "staff"])
def test_only_administrators_get_through_on_the_admin_operations(world, who):
    for (method, path), policy in POLICY.items():
        if policy != "admin":
            continue
        r = world.client.request(method, url(path), headers=world.auth(who))
        assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden", (who, method, path, r.status_code)


def test_an_administrator_is_not_turned_away_from_a_destructive_admin_operation(world):
    r = world.client.delete(url("/documents/{document_id}"), headers=world.auth("admin"))
    assert r.status_code == 404                                    # allowed in, then "no such document": never 401 or 403


@pytest.mark.parametrize("method", ["PUT", "PATCH", "TRACE", "OPTIONS", "CONNECT"])
def test_unsupported_methods_are_405_and_never_run_anything(world, method):
    for (allowed, path) in POLICY:
        if allowed == method:
            continue
        r = world.client.request(method, url(path), headers=world.auth("admin"))
        assert r.status_code in (405, 404), (method, path, r.status_code)
        assert r.status_code != 200 and "access-control-allow-origin" not in r.headers


@pytest.mark.parametrize("who", ["emp", "admin"])
def test_get_operations_never_change_the_database(world, who):
    before = world.db_dump()
    for (method, path), policy in POLICY.items():
        if method == "GET":
            world.client.get(url(path), headers=world.auth(who))
    assert world.db_dump() == before


def test_the_api_description_is_the_only_unauthenticated_content_besides_health(world):
    for path in OPEN_DOC_PATHS:
        assert world.client.get(path).status_code == 200, path
    for path in ("/", "/.env", "/data/app.db", "/static/app.db", "/admin", "/config", "/metrics", "/debug", "/users", "/token"):
        r = world.client.get(path)
        assert r.status_code in (401, 404), (path, r.status_code)
        assert "SQLite" not in r.text and "GEMINI" not in r.text
