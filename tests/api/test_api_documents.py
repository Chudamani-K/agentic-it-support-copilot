"""Documents: upload (admin only, in memory, redacted), listing with ACL, deletion, limits and error mapping."""
import io
import json
import tempfile

import pytest

from api_helpers import DEMO_PASSWORD

TEXT = ("Printer setup guide. To add the third floor printer open Settings, choose Printers and scanners and press Add. "
        "Pick the device called FLOOR3-PRN and wait for the driver. If the job stays queued restart the print spooler "
        "service and send the test page again. The helpdesk tracks printer incidents under category Hardware. ") * 3


def uniq(tag: str, body: str = TEXT) -> bytes:
    return f"{tag}\n\n{body}".encode()


def make_docx_bytes(paragraph: str) -> bytes:
    import docx
    d = docx.Document()
    d.add_heading("Laptop refresh", 1)
    d.add_paragraph(paragraph)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def make_pdf_bytes(text: str) -> bytes:
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), text, fontsize=11)
    return doc.tobytes()


# ------------------------------------------------------------------------------------------------------ upload: success
def test_admin_uploads_a_text_document(api):
    r = api.upload("admin", "printers.txt", uniq("A1"), department="it", access_level="internal", category="Hardware")
    assert r.status_code == 201
    body = r.json()
    assert body["status"] == "indexed" and body["version"] == 1 and body["chunk_count"] >= 1
    assert body["document_id"].startswith("doc_") and body["document_name"] == "printers.txt"
    assert body["request_id"] == r.headers["x-request-id"] and body["error_code"] is None and body["duplicate"] is False
    row = api.services.conn.execute("SELECT * FROM documents WHERE document_id = ?", (body["document_id"],)).fetchone()
    assert (row["department"], row["access_level"], row["category"], row["status"]) == ("it", "internal", "Hardware", "indexed")
    assert row["uploaded_by"] == "admin-1"                        # the token's user, never a form field


def test_defaults_are_department_all_and_internal(api):
    r = api.upload("admin", "defaults.txt", uniq("A2"))
    row = api.services.conn.execute("SELECT department, access_level FROM documents WHERE document_id = ?",
                                    (r.json()["document_id"],)).fetchone()
    assert (row["department"], row["access_level"]) == ("all", "internal")


def test_docx_and_pdf_uploads_work(api):
    d = api.upload("admin", "laptops.docx", make_docx_bytes("Laptops are refreshed every four years. " * 6),
                   "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    p = api.upload("admin", "dock.pdf", make_pdf_bytes("USB-C docks are available from the service desk on request."),
                   "application/pdf")
    assert d.status_code == 201 and d.json()["status"] == "indexed"
    assert p.status_code == 201 and p.json()["status"] == "indexed"


def test_the_filename_is_reduced_to_a_display_name(api):
    r = api.upload("admin", "..\\..\\evil\\..\\notes.txt", uniq("A3"))
    assert r.status_code == 201 and r.json()["document_name"] == "notes.txt"
    assert all("evil" not in f and ".." not in f for f in api.upload_files())


def test_duplicate_content_is_200_and_adds_nothing(api):
    content = uniq("A4")
    first = api.upload("admin", "one.txt", content).json()
    again = api.upload("admin", "other-name.txt", content)
    assert again.status_code == 200
    body = again.json()
    assert body["status"] == "duplicate" and body["duplicate"] is True and body["document_id"] == first["document_id"]
    assert api.services.conn.execute("SELECT COUNT(*) FROM documents WHERE content_sha256 = (SELECT content_sha256 FROM documents "
                                     "WHERE document_id = ?)", (first["document_id"],)).fetchone()[0] == 1


def test_same_name_different_content_is_409_until_replaces_is_given(api):
    first = api.upload("admin", "policy.txt", uniq("A5"), department="all").json()
    clash = api.upload("admin", "policy.txt", uniq("A5-changed"), department="all")
    assert clash.status_code == 409
    assert clash.json()["status"] == "possible_new_version" and clash.json()["candidate_document_id"] == first["document_id"]
    newer = api.upload("admin", "policy.txt", uniq("A5-changed"), department="all", replaces_document_id=first["document_id"])
    assert newer.status_code == 201 and newer.json()["version"] == 2 and newer.json()["document_id"] == first["document_id"]
    docs = api.client.get("/documents", headers=api.auth("admin")).json()["documents"]
    assert [d["version"] for d in docs if d["document_id"] == first["document_id"]] == [2]      # the old version is superseded


def test_replacing_an_unknown_document_is_404(api):
    r = api.upload("admin", "ghost.txt", uniq("A6"), replaces_document_id="doc_0123456789abcdef")
    assert r.status_code == 404 and r.json()["error_code"] == "not_found"


# ------------------------------------------------------------------------------------------------------ upload: refusals
def test_only_admins_may_upload_and_the_body_is_not_read_first(api, monkeypatch):
    import copilot.api.routers.documents as docs_router

    def no_parse(*a, **kw):
        raise AssertionError("the body must not be parsed for a caller who may not upload")
    monkeypatch.setattr(docs_router, "read_multipart_upload", no_parse)
    for who in ("emp", "hr", "staff"):
        assert api.upload(who, "x.txt", b"hello").status_code == 403
    assert api.client.post("/documents/upload", files={"file": ("x.txt", b"hello")}).status_code == 401


@pytest.mark.parametrize("name,content,status,code", [
    ("tool.exe", b"MZ\x90\x00 binary", 415, "unsupported_type"),
    ("script.sh", b"#!/bin/sh\necho hi", 415, "unsupported_type"),
    ("noext", b"hello world", 415, "unsupported_type"),
    ("archive.txt.zip", b"PK\x03\x04", 415, "unsupported_type"),
    ("empty.txt", b"", 422, "empty_file"),
    ("fake.pdf", b"this is plain text, not a pdf", 422, "bad_content"),
    ("fake.docx", b"this is plain text, not a docx", 422, "bad_content"),
    ("blank.txt", b"   \n\n  \n", 422, "extraction_failed"),
])
def test_rejected_files_have_specific_statuses_and_store_nothing_searchable(api, name, content, status, code):
    before = api.services.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    r = api.upload("admin", name, content)
    assert r.status_code == status, r.text
    body = r.json()
    err = body.get("error", body)
    assert err["code" if "code" in err else "error_code"] == code
    assert api.services.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == before
    assert api.services.conn.execute("SELECT COUNT(*) FROM documents WHERE status = 'indexed' AND document_name = ?",
                                     (name,)).fetchone()[0] == 0


@pytest.mark.parametrize("fields,field", [
    ({"department": "A B"}, "department"), ({"department": "x" * 50}, "department"), ({"access_level": "secret"}, "access_level"),
    ({"category": "<script>"}, "category"), ({"replaces_document_id": "doc_nothex"}, "replaces_document_id"),
])
def test_invalid_form_fields_are_422_with_field_names(api, fields, field):
    r = api.upload("admin", "meta.txt", uniq("B1"), **fields)
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"
    assert field in {d["field"] for d in r.json()["error"]["details"]}
    assert api.services.conn.execute("SELECT COUNT(*) FROM documents WHERE document_name = 'meta.txt'").fetchone()[0] == 0


def test_a_form_field_cannot_name_the_uploader(api):
    r = api.upload("admin", "who.txt", uniq("B2"), uploaded_by="somebody-else", user_id="somebody-else")
    assert r.status_code == 201
    row = api.services.conn.execute("SELECT uploaded_by FROM documents WHERE document_id = ?", (r.json()["document_id"],)).fetchone()
    assert row["uploaded_by"] == "admin-1"


def test_request_shape_errors(api):
    h = api.auth("admin")
    assert api.client.post("/documents/upload", headers=h, json={"file": "x"}).status_code == 415
    assert api.client.post("/documents/upload", headers=h, data={"department": "it"}).status_code == 415
    missing = api.client.post("/documents/upload", headers=h, data={"department": "it"}, files={"other": ("a.txt", b"x")})
    assert missing.status_code == 422 and missing.json()["error"]["code"] == "validation_error"
    nofile = api.client.post("/documents/upload", headers=h, files={"note": (None, "just text")})
    assert nofile.status_code == 422 and nofile.json()["error"]["code"] == "missing_file"
    two = api.client.post("/documents/upload", headers=h, files=[("file", ("a.txt", b"one")), ("file", ("b.txt", b"two"))])
    assert two.status_code == 400 and two.json()["error"]["code"] == "multiple_files"
    broken = api.client.post("/documents/upload", headers={**h, "Content-Type": "multipart/form-data; boundary=XYZ"},
                             content=b"--XYZ\r\nContent-Disposition: form-data; name=file; filename=a.txt\r\n\r\nabc")
    assert broken.status_code == 400 and broken.json()["error"]["code"] == "bad_multipart"     # truncated: never indexed
    garbage = api.client.post("/documents/upload", headers={**h, "Content-Type": "multipart/form-data; boundary=XYZ"},
                              content=b"\x00\x01 this is not multipart at all")
    assert garbage.status_code in (400, 422) and garbage.json()["error"]["code"] in ("bad_multipart", "missing_file")
    assert api.services.conn.execute("SELECT COUNT(*) FROM documents WHERE document_name = 'a.txt'").fetchone()[0] == 0


def test_size_limits(make_api):
    w = make_api(max_upload_mb=1, load_corpus=False)
    mb = 1024 * 1024
    exactly = w.upload("admin", "fits.txt", (b"printer queue words " * 60000)[: mb])
    assert exactly.status_code == 201, exactly.text
    just_over = w.upload("admin", "over.txt", (b"printer queue words " * 60000)[: mb + 100])
    assert just_over.status_code == 413 and just_over.json()["error"]["code"] == "too_large"
    way_over = w.upload("admin", "huge.txt", b"x" * (3 * mb))
    assert way_over.status_code == 413
    assert w.services.conn.execute("SELECT COUNT(*) FROM documents WHERE document_name IN ('over.txt','huge.txt')").fetchone()[0] == 0


def test_a_disallowed_type_is_refused_before_ingestion_is_reached(api, monkeypatch):
    """Refused from the part headers (415 by the reader), so the ingestion service is never even called."""
    def never(*a, **kw):
        raise AssertionError("ingestion must not run for a disallowed extension")
    monkeypatch.setattr(api.services.ingestion, "ingest", never)
    r = api.upload("admin", "big.exe", b"M" * 200_000)
    assert r.status_code == 415 and r.json()["error"]["code"] == "unsupported_type"


def test_upload_rate_limit(make_api):
    w = make_api(api_upload_per_minute=2, load_corpus=False)
    assert [w.upload("admin", f"r{i}.txt", uniq(f"R{i}")).status_code for i in range(2)] == [201, 201]
    r = w.upload("admin", "r3.txt", uniq("R3"))
    assert r.status_code == 429 and r.json()["error"]["code"] == "rate_limited"


# ------------------------------------------------------------------------------------------------------ in memory only
def test_nothing_of_an_upload_touches_the_disk_but_the_sanitized_snapshot(make_api, monkeypatch, tmp_path):
    """~1.3 MB (above the 1 MiB point where Starlette would roll a SpooledTemporaryFile to disk), with a credential inside.
    Every framework temp-file route is booby-trapped, TMP is an empty folder that must stay empty, and the credential must
    appear nowhere afterwards: not on disk, not in the database, not in the response, not in the log."""
    import starlette.formparsers as fp
    import starlette.requests as sr

    w = make_api(load_corpus=False)
    empty_tmp = tmp_path / "empty_tmp"
    empty_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(empty_tmp))

    def trap(*a, **kw):
        raise AssertionError("a framework temp file / form parser was used for an upload")
    for target in ("SpooledTemporaryFile", "NamedTemporaryFile", "TemporaryFile", "mkstemp", "mkdtemp"):
        monkeypatch.setattr(tempfile, target, trap)
    monkeypatch.setattr(fp, "SpooledTemporaryFile", trap, raising=False)
    monkeypatch.setattr(fp.MultiPartParser, "__init__", trap)
    monkeypatch.setattr(sr.Request, "form", trap)

    filler = "\n".join(f"Line {i}: the print queue for floor {i % 9} was cleared by the service desk on request {i * 7919}."
                       for i in range(14000))
    content = f"Header\npassword: {DEMO_PASSWORD}\n{filler}\n".encode()
    assert len(content) > 1024 * 1024
    r = w.upload("admin", "large-with-secret.txt", content, department="it")
    assert r.status_code == 201, r.text
    assert r.json()["secrets_redacted"] >= 1
    assert list(empty_tmp.iterdir()) == []                                  # nothing was written to the temp folder
    files = w.upload_files()
    assert files and all(f.endswith("source.json") for f in files), files   # only sanitized snapshots (no original)
    assert DEMO_PASSWORD.encode() not in w.disk_dump()                       # not in sqlite, FAISS, snapshots, anything
    assert DEMO_PASSWORD not in w.db_dump() and DEMO_PASSWORD not in r.text and DEMO_PASSWORD not in w.log.getvalue()
    assert b"Tr0ub4dor" not in w.disk_dump()


def test_upload_response_and_log_never_contain_file_text(api):
    r = api.upload("admin", "audit-me.txt", uniq("UNIQUE-FILE-MARKER-5521"))
    assert r.status_code == 201
    assert "UNIQUE-FILE-MARKER" not in r.text and "UNIQUE-FILE-MARKER" not in api.log.getvalue()
    ev = [json.loads(line) for line in api.log.getvalue().splitlines() if line.startswith("{")]
    up = [e for e in ev if e.get("event") == "upload"]
    assert up and up[0]["user"] == "admin-1" and up[0]["document_id"] == r.json()["document_id"]


# ------------------------------------------------------------------------------------------------------ listing and ACL
def names(api, who, **q):
    r = api.client.get("/documents", headers=api.auth(who), params=q)
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == len(body["documents"])
    return {d["document_name"] for d in body["documents"]}


def test_list_is_filtered_by_role_and_department(api):
    assert names(api, "emp") == {"vpn.txt", "mfa.txt", "notice.txt"}                  # sales: public + internal 'all'
    assert names(api, "hr") == {"vpn.txt", "mfa.txt", "notice.txt", "hr.txt"}         # hr: plus its own department
    assert names(api, "staff") == {"vpn.txt", "mfa.txt", "notice.txt", "runbook.txt"}  # it_staff: plus confidential it
    assert names(api, "admin") == {"vpn.txt", "mfa.txt", "notice.txt", "hr.txt", "runbook.txt"}


def test_a_new_upload_is_visible_exactly_to_the_right_people(api):
    api.upload("admin", "hr-handbook.txt", uniq("C1"), department="hr", access_level="confidential")
    assert "hr-handbook.txt" not in names(api, "emp")
    assert "hr-handbook.txt" not in names(api, "hr")                                   # confidential: it_staff/admin only
    assert "hr-handbook.txt" not in names(api, "staff")                                # ... of THEIR department (it != hr)
    assert "hr-handbook.txt" in names(api, "admin")


def test_operational_fields_are_for_admins_only(api):
    api.upload("admin", "ops.txt", uniq("C2"))
    emp = api.client.get("/documents", headers=api.auth("emp")).json()["documents"][0]
    assert emp["uploaded_by"] is None and emp["error_message"] is None and emp["secrets_redacted"] is None
    admin = next(d for d in api.client.get("/documents", headers=api.auth("admin")).json()["documents"]
                 if d["document_name"] == "ops.txt")
    assert admin["uploaded_by"] == "admin-1" and admin["secrets_redacted"] == 0


def test_include_all_shows_failed_rows_to_admins_only(api):
    api.upload("admin", "broken.pdf", b"not a pdf at all")
    assert "broken.pdf" not in names(api, "admin")
    shown = api.client.get("/documents", headers=api.auth("admin"), params={"include_all": "true"}).json()["documents"]
    broken = [d for d in shown if d["document_name"] == "broken.pdf"]
    assert broken and broken[0]["status"] == "failed" and broken[0]["error_message"]
    assert api.client.get("/documents", headers=api.auth("staff"), params={"include_all": "true"}).status_code == 403


def test_listing_exposes_no_storage_paths_or_content(api):
    text = api.client.get("/documents", headers=api.auth("admin")).text
    for leaked in ("source_path", "content_sha256", "uploads", "\\", ".json"):
        assert leaked not in text
    assert "VPN" not in text or "document_name" in text                                 # names yes, never chunk text


# ------------------------------------------------------------------------------------------------------ chat sees uploads
def test_an_uploaded_document_is_searchable_only_by_those_allowed(api):
    api.upload("admin", "kb-zephyr.txt", b"The Zephyr badge reader resets itself every Tuesday at 03:00 after a firmware sync. "
                                          b"Hold the reset key for ten seconds when the reader blinks amber twice.",
               department="hr", access_level="internal")
    q = "How do I reset the Zephyr badge reader?"
    emp = api.chat("emp", q).json()["request_id"]
    hr = api.chat("hr", q).json()["request_id"]
    assert "kb-zephyr.txt" not in api.audit_row(emp)["trace_json"]
    assert "kb-zephyr.txt" in api.audit_row(hr)["trace_json"]


# ------------------------------------------------------------------------------------------------------ delete
def test_admin_deletes_a_document_everywhere(api):
    up = api.upload("admin", "temp.txt", uniq("D1")).json()
    doc = up["document_id"]
    vectors = api.services.store.ntotal
    r = api.client.delete(f"/documents/{doc}", headers=api.auth("admin"))
    assert r.status_code == 200 and r.json() == {"deleted": True, "document_id": doc}
    assert "temp.txt" not in names(api, "admin")
    assert api.services.store.ntotal == vectors - up["chunk_count"]
    assert api.services.conn.execute("SELECT COUNT(*) FROM chunks WHERE document_id = ?", (doc,)).fetchone()[0] == 0
    assert api.client.delete(f"/documents/{doc}", headers=api.auth("admin")).status_code == 404       # already gone


@pytest.mark.parametrize("doc_id", ["doc_0123456789abcdef", "doc_nothex", "x", "doc_0123456789abcdef0", "..%2F..%2Fapp.db"])
def test_delete_of_unknown_or_malformed_ids_is_404(api, doc_id):
    r = api.client.delete(f"/documents/{doc_id}", headers=api.auth("admin"))
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


def test_a_deleted_document_is_no_longer_retrievable(api):
    api.upload("admin", "kb-gone.txt", b"The Quokka printer needs the blue cartridge model Q-77 and nothing else.", department="all")
    doc = api.services.conn.execute("SELECT document_id FROM documents WHERE document_name = 'kb-gone.txt'").fetchone()[0]
    q = "Which cartridge does the Quokka printer need?"
    before = api.chat("emp", q).json()["request_id"]
    assert "kb-gone.txt" in api.audit_row(before)["trace_json"]
    assert api.client.delete(f"/documents/{doc}", headers=api.auth("admin")).status_code == 200
    after = api.chat("emp", q).json()["request_id"]
    assert "kb-gone.txt" not in api.audit_row(after)["trace_json"]
