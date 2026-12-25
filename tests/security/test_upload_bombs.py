"""Decompression-bomb and slow-document defence for DOCX uploads (found by the Phase 9 security probe).

The upload limit (20 MB) bounds the COMPRESSED size only. Before the fix, a 42 KB .docx holding 61,680 empty paragraphs kept the
server's single lock busy for 97 s (python-docx looked the default style up by scanning every style definition for every
paragraph), and a larger one would have kept it busy for minutes or exhausted memory. These tests pin the three defences:
the declared uncompressed size, the number of ZIP parts and body elements are checked before anything is parsed, and extraction
speed no longer depends on how many styles the document defines."""
from __future__ import annotations

import io
import time
import zipfile

import docx
import pytest

from api_helpers import ApiWorld
from copilot.ingestion import extract as extract_module
from copilot.ingestion.extract import ExtractionError, extract

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
PARAGRAPH = b"<w:p><w:r><w:t>x</w:t></w:r></w:p>"


def docx_with_body(body: bytes) -> bytes:
    """A real .docx whose word/document.xml is replaced by `body` (everything else is python-docx's default template)."""
    template = io.BytesIO()
    docx.Document().save(template)
    source = zipfile.ZipFile(template)
    out = io.BytesIO()
    xml = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {W}><w:body>').encode() + body + b"</w:body></w:document>"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as target:
        for info in source.infolist():
            target.writestr(info.filename, xml if info.filename == "word/document.xml" else source.read(info.filename))
    return out.getvalue()


def test_a_normal_document_with_many_paragraphs_still_extracts_and_keeps_its_styles():
    d = docx.Document()
    d.add_heading("Printer guide", level=1)
    d.add_paragraph("Restart the Print Spooler.", style="List Number")
    d.add_paragraph("Plain paragraph.")
    for i in range(300):
        d.add_paragraph(f"filler paragraph number {i}")
    buf = io.BytesIO()
    d.save(buf)
    blocks = extract(buf.getvalue(), "docx").blocks
    assert [(b.kind, b.text) for b in blocks[:3]] == [("heading", "Printer guide"), ("list_item", "1. Restart the Print Spooler."),
                                                       ("paragraph", "Plain paragraph.")]
    assert len(blocks) == 303


def test_extraction_time_does_not_grow_with_the_number_of_styles_times_paragraphs():
    """Before the fix 5,000 paragraphs took about 8 s here (about 1.7 ms each); now about 0.5 s. The bound leaves a 10x margin."""
    data = docx_with_body(PARAGRAPH * 5000)
    started = time.perf_counter()
    blocks = extract(data, "docx").blocks
    assert len(blocks) == 5000
    assert time.perf_counter() - started < 5.0


def test_a_docx_that_declares_a_huge_uncompressed_size_is_refused_before_it_is_parsed(monkeypatch):
    big = zipfile.ZipInfo("word/document.xml")
    big.compress_type = zipfile.ZIP_DEFLATED                                                # (a ZipInfo defaults to STORED)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", b"<Types/>")
        z.writestr(big, b"\0" * (extract_module.MAX_DOCX_UNCOMPRESSED_BYTES + 1024 * 1024))     # ~65 MB of zeros: about 65 KB zipped
    data = out.getvalue()
    assert len(data) < 200_000                                                              # a tiny upload
    monkeypatch.setattr(docx, "Document", lambda *a, **k: pytest.fail("python-docx must not be reached"))
    started = time.perf_counter()
    with pytest.raises(ExtractionError, match="decompression bomb"):
        extract(data, "docx")
    assert time.perf_counter() - started < 2.0


def test_a_docx_with_too_many_zip_parts_is_refused():
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for i in range(extract_module.MAX_DOCX_ENTRIES + 1):
            z.writestr(f"p{i}", b"")
    with pytest.raises(ExtractionError, match="too many parts"):
        extract(out.getvalue(), "docx")


def test_a_docx_with_too_many_body_elements_is_refused_quickly():
    data = docx_with_body(PARAGRAPH * (extract_module.MAX_DOCX_BODY_ELEMENTS + 1))
    assert len(data) < 1_000_000
    started = time.perf_counter()
    with pytest.raises(ExtractionError, match="paragraphs and tables"):
        extract(data, "docx")
    assert time.perf_counter() - started < 5.0


@pytest.mark.parametrize("payload", [b"PK\x03\x04" + b"\x00" * 64, b"PK" + b"A" * 1000, b"PK\x05\x06" + b"\x00" * 18])
def test_a_damaged_zip_is_a_clean_extraction_error(payload):
    with pytest.raises(ExtractionError, match="malformed DOCX"):
        extract(payload, "docx")


def test_through_the_api_a_bomb_is_a_422_that_leaves_nothing_behind(tmp_path):
    world = ApiWorld(tmp_path, load_corpus=False)
    try:
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("word/document.xml", b"\0" * (extract_module.MAX_DOCX_UNCOMPRESSED_BYTES + 4096))
        started = time.perf_counter()
        r = world.upload("admin", "bomb.docx", out.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        assert time.perf_counter() - started < 5.0
        body = r.json()
        assert r.status_code == 422 and body["status"] == "failed" and body["error_code"] == "extraction_failed"
        assert "decompression bomb" in body["message"]
        assert world.upload_files() == [] and world.client.get("/health").json()["documents_indexed"] == 0
        assert world.services.lock.acquire(blocking=False)                                        # the single lock is free again
        world.services.lock.release()
    finally:
        world.close()
