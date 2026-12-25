import io

import pytest

from copilot.ingestion.extract import ExtractionError, clean_text, extract


def kinds(extraction):
    return [(b.kind, b.text) for b in extraction.blocks]


# ------------------------------------------------------------------ cleaning
def test_clean_text_removes_control_and_zero_width_and_collapses_spaces():
    assert clean_text("a​b\x00c    d\t\te") == "abc d e"


# ------------------------------------------------------------------ TXT
def test_txt_markdown_headings_paragraphs_lists_and_wrapped_paragraph():
    text = (
        "# Guide\n\nIntro line one\nand line two.\n\n## Steps\n\n"
        "1. Open the app\n2. Click Connect\n   then wait\n- bullet one\n"
    )
    result = extract(text.encode(), "txt")
    assert kinds(result) == [
        ("heading", "Guide"), ("paragraph", "Intro line one and line two."), ("heading", "Steps"),
        ("list_item", "1. Open the app"), ("list_item", "2. Click Connect then wait"), ("list_item", "- bullet one"),
    ]
    assert [b.level for b in result.blocks if b.kind == "heading"] == [1, 2]
    assert result.blocks[3].ordered and not result.blocks[5].ordered


def test_txt_setext_and_caps_headings():
    result = extract(b"Title\n=====\n\nbody text\n\nTROUBLESHOOTING TIPS\n\nmore body\n", "txt")
    assert [(b.kind, b.text) for b in result.blocks if b.kind == "heading"] == [
        ("heading", "Title"), ("heading", "Troubleshooting Tips")]


def test_txt_pipe_table():
    text = "| Code | Meaning |\n|---|---|\n| GC-1 | Bad |\n| GC-2 | Worse |\n"
    result = extract(text.encode(), "txt")
    assert result.blocks[0].kind == "table"
    assert result.blocks[0].rows == [["Code", "Meaning"], ["GC-1", "Bad"], ["GC-2", "Worse"]]


def test_txt_encodings_and_binary_rejection():
    assert extract("naïve café".encode("utf-8-sig"), "txt").blocks[0].text == "naïve café"
    assert extract("naïve café".encode("cp1252"), "txt").blocks[0].text == "naïve café"
    assert extract("héllo wörld".encode("utf-16"), "txt").blocks[0].text == "héllo wörld"
    with pytest.raises(ExtractionError, match="binary"):
        extract(b"abc\x00\x00\x01binary", "txt")


def test_empty_or_whitespace_only_text_is_rejected():
    with pytest.raises(ExtractionError, match="no extractable text"):
        extract(b"   \n\n  \n", "txt")
    with pytest.raises(ExtractionError, match="no extractable text"):
        extract(b"# Only a heading\n", "txt")


# ------------------------------------------------------------------ DOCX
def make_docx(build):
    import docx

    d = docx.Document()
    build(d)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_docx_headings_lists_tables_and_page_breaks():
    from docx.enum.text import WD_BREAK

    def build(d):
        d.add_heading("Guide", 1)
        d.add_paragraph("Intro paragraph.")
        d.add_heading("Steps", 2)
        d.add_paragraph("Open the app", style="List Number")
        d.add_paragraph("Click connect", style="List Number")
        d.add_paragraph("a bullet", style="List Bullet")
        t = d.add_table(rows=2, cols=2)
        t.cell(0, 0).text, t.cell(0, 1).text = "Code", "Meaning"
        t.cell(1, 0).text, t.cell(1, 1).text = "E1", "Bad"
        d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        d.add_paragraph("Second page text.")

    result = extract(make_docx(build), "docx")
    got = [(b.kind, b.level or None) for b in result.blocks]
    assert got[0] == ("heading", 1) and got[2] == ("heading", 2)
    assert [b.kind for b in result.blocks[3:5]] == ["list_item", "list_item"] and result.blocks[3].ordered
    assert result.blocks[5].kind == "list_item" and not result.blocks[5].ordered
    table = next(b for b in result.blocks if b.kind == "table")
    assert table.rows == [["Code", "Meaning"], ["E1", "Bad"]]
    assert result.blocks[-1].text == "Second page text." and result.blocks[-1].page == 2
    assert result.page_count == 2


def test_docx_malformed_and_empty():
    with pytest.raises(ExtractionError):
        extract(b"PK\x03\x04 this is not really a zip", "docx")
    with pytest.raises(ExtractionError):
        extract(b"hello", "docx")
    with pytest.raises(ExtractionError, match="no extractable text"):
        extract(make_docx(lambda d: None), "docx")


# ------------------------------------------------------------------ PDF
def make_pdf(pages):
    """pages: list of list of (text, fontsize, y) tuples."""
    import pymupdf

    doc = pymupdf.open()
    for items in pages:
        page = doc.new_page()
        for text, size, y in items:
            page.insert_text((72, y), text, fontsize=size)
    return doc.tobytes()


def test_pdf_headings_by_font_size_paragraphs_lists_and_page_numbers():
    pdf = make_pdf([
        [("Network Guide", 20, 80), ("Overview", 15, 120),
         ("This is a normal paragraph of body text.", 11, 150),
         ("1. Open the client", 11, 190), ("2. Press connect", 11, 205)],
        [("Troubleshooting", 15, 80), ("Restart the router and retry the connection.", 11, 110)],
    ])
    result = extract(pdf, "pdf")
    assert result.page_count == 2
    by_text = {b.text: b for b in result.blocks}
    assert by_text["Network Guide"].kind == "heading" and by_text["Network Guide"].level == 1
    assert by_text["Overview"].kind == "heading" and by_text["Overview"].level == 2
    assert by_text["This is a normal paragraph of body text."].kind == "paragraph"
    assert by_text["1. Open the client"].kind == "list_item" and by_text["1. Open the client"].ordered
    assert by_text["Troubleshooting"].page == 2 and by_text["Restart the router and retry the connection."].page == 2


def test_pdf_repeated_headers_footers_and_page_numbers_are_dropped():
    pages = []
    for n in range(1, 5):
        pages.append([("NORTHWIND CONFIDENTIAL HEADER", 9, 30), (f"Page {n}", 9, 820),
                      (f"Unique body text for page {n} describing something.", 11, 200)])
    result = extract(make_pdf(pages), "pdf")
    texts = " ".join(b.text for b in result.blocks)
    assert "NORTHWIND CONFIDENTIAL HEADER" not in texts and "Page 2" not in texts
    assert all(f"Unique body text for page {n}" in texts for n in range(1, 5))


def test_pdf_malformed_encrypted_and_scanned():
    import pymupdf

    with pytest.raises(ExtractionError):
        extract(b"%PDF-1.7\nthis is garbage", "pdf")
    with pytest.raises(ExtractionError):
        extract(b"not a pdf at all", "pdf")

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 100), "secret text for encrypted pdf test")
    encrypted = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    with pytest.raises(ExtractionError, match="password"):
        extract(encrypted, "pdf")

    blank = pymupdf.open()
    blank.new_page()
    with pytest.raises(ExtractionError, match="scanned|no extractable"):
        extract(blank.tobytes(), "pdf")
