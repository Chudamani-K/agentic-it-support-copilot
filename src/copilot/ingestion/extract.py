"""Text extraction: PDF / DOCX / TXT -> structural blocks (headings, paragraphs, lists, tables).

Every block is cleaned (control characters, odd whitespace). Page numbers are real for PDFs,
approximate for DOCX (explicit page breaks only), and 1 for plain text.
"""
from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from collections import Counter

from copilot.schemas import Block, Extraction


class ExtractionError(Exception):
    """The file is malformed, encrypted, empty, or otherwise cannot be read."""


# ----------------------------------------------------------------------------- cleaning
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​‌‍⁠﻿]")
_SPACES = re.compile(r"[ \t  -   　]+")


def clean_text(text: str) -> str:
    """Normalize unicode, drop control/zero-width characters, collapse runs of spaces."""
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL.sub("", text)
    text = _SPACES.sub(" ", text)
    return text.strip()


# List items: "1. step", "2) step", "- item", "* item", "• item"
_LIST_ITEM = re.compile(r"^\s*(?P<marker>\d{1,3}[.)]|[-*•●▪])\s+(?P<body>\S.*)$")


def _normalize_list_marker(marker: str) -> tuple[str, bool]:
    if marker[0].isdigit():
        return marker, True
    return "-", False


# ----------------------------------------------------------------------------- dispatch
def extract(data: bytes, file_type: str) -> Extraction:
    if file_type == "txt":
        result = _extract_txt(data)
    elif file_type == "docx":
        result = _extract_docx(data)
    elif file_type == "pdf":
        result = _extract_pdf(data)
    else:  # pragma: no cover - validated earlier
        raise ExtractionError(f"unsupported file type: {file_type}")
    blocks = [b for b in result.blocks if (b.text.strip() or b.rows)]
    if not any(b.kind != "heading" for b in blocks):
        raise ExtractionError("the document contains no extractable text")
    return Extraction(blocks=blocks, page_count=result.page_count)


# ----------------------------------------------------------------------------- TXT
def _decode_text(data: bytes) -> str:
    if b"\x00" in data[:4096] and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise ExtractionError("file looks binary, not text")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError as exc:
            raise ExtractionError("invalid UTF-16 text") from exc
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


_MD_HEADING = re.compile(r"^(#{1,6})\s+(?P<title>\S.*?)\s*#*\s*$")
_SETEXT = re.compile(r"^(=+|-+)\s*$")
_TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def _is_caps_heading(line: str) -> bool:
    s = line.strip()
    letters = [c for c in s if c.isalpha()]
    return (
        3 <= len(s) <= 80
        and len(letters) >= 3
        and s.isupper()
        and not s.endswith((".", ",", ";"))
        and not _LIST_ITEM.match(s)
    )


def _extract_txt(data: bytes) -> Extraction:
    text = _decode_text(data).replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    blocks: list[Block] = []
    para: list[str] = []

    def flush_para() -> None:
        if para:
            blocks.append(Block("paragraph", clean_text(" ".join(para)), page=1))
            para.clear()

    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            flush_para()
            i += 1
            continue

        m = _MD_HEADING.match(stripped)
        if m:
            flush_para()
            blocks.append(Block("heading", clean_text(m.group("title")), page=1, level=len(m.group(1))))
            i += 1
            continue

        # setext heading: a single text line underlined with === or ---
        if (
            i + 1 < len(lines)
            and _SETEXT.match(lines[i + 1].strip() or "x")
            and len(lines[i + 1].strip()) >= 3
            and not para
            and not _LIST_ITEM.match(stripped)
        ):
            level = 1 if lines[i + 1].strip().startswith("=") else 2
            blocks.append(Block("heading", clean_text(stripped), page=1, level=level))
            i += 2
            continue

        # pipe table
        if _TABLE_LINE.match(stripped):
            flush_para()
            rows: list[list[str]] = []
            while i < len(lines) and _TABLE_LINE.match(lines[i].strip()):
                row_line = lines[i].strip()
                if not _TABLE_SEP.match(row_line):
                    rows.append([clean_text(c) for c in row_line.strip("|").split("|")])
                i += 1
            if rows:
                blocks.append(Block("table", page=1, rows=rows))
            continue

        # list item (with indented continuation lines)
        m = _LIST_ITEM.match(line)
        if m:
            flush_para()
            marker, ordered = _normalize_list_marker(m.group("marker"))
            body = [m.group("body").strip()]
            i += 1
            while (
                i < len(lines)
                and lines[i].strip()
                and lines[i].startswith((" ", "\t"))
                and not _LIST_ITEM.match(lines[i])
            ):
                body.append(lines[i].strip())
                i += 1
            blocks.append(Block("list_item", clean_text(f"{marker} " + " ".join(body)), page=1, ordered=ordered))
            continue

        # ALL-CAPS line standing alone between blank lines -> heading
        prev_blank = i == 0 or not lines[i - 1].strip()
        next_blank = i + 1 >= len(lines) or not lines[i + 1].strip()
        if prev_blank and next_blank and _is_caps_heading(stripped):
            flush_para()
            blocks.append(Block("heading", clean_text(stripped.title()), page=1, level=2))
            i += 1
            continue

        para.append(stripped)
        i += 1
    flush_para()
    return Extraction(blocks=blocks, page_count=1)


# ----------------------------------------------------------------------------- DOCX
# A DOCX is a ZIP file. The upload limit (MAX_UPLOAD_MB) bounds the COMPRESSED size only: a few kilobytes of repeated XML can
# declare gigabytes, and extraction would then hold the server's single lock for minutes (measured by a security probe: a 42 KB file
# of 61,680 empty paragraphs took 97 s). The sizes below are read from the ZIP directory BEFORE anything is decompressed.
# `zipfile` never reads more bytes of a member than it declares, so the declared sizes are a real upper bound.
MAX_DOCX_UNCOMPRESSED_BYTES = 64 * 1024 * 1024
MAX_DOCX_ENTRIES = 2000
MAX_DOCX_BODY_ELEMENTS = 100_000          # paragraphs and tables in the body (a 500-page manual has about 20,000)


def _check_docx_container(data: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            parts = archive.infolist()
    except Exception as exc:                                     # BadZipFile, NotImplementedError (unsupported compression) ...
        raise ExtractionError(f"malformed DOCX: {type(exc).__name__}") from exc
    if len(parts) > MAX_DOCX_ENTRIES:
        raise ExtractionError(f"the DOCX has too many parts ({len(parts)}; the limit is {MAX_DOCX_ENTRIES})")
    expanded = sum(part.file_size for part in parts)
    if expanded > MAX_DOCX_UNCOMPRESSED_BYTES:
        raise ExtractionError(f"the DOCX expands to {expanded // (1024 * 1024)} MB; the limit is "
                              f"{MAX_DOCX_UNCOMPRESSED_BYTES // (1024 * 1024)} MB (possible decompression bomb)")


def _extract_docx(data: bytes) -> Extraction:
    import docx  # python-docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    if not data.startswith(b"PK"):
        raise ExtractionError("not a valid DOCX file (missing ZIP signature)")
    _check_docx_container(data)
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:  # BadZipFile, KeyError, PackageNotFoundError, XML errors ...
        raise ExtractionError(f"malformed DOCX: {type(exc).__name__}") from exc

    blocks: list[Block] = []
    page = 1
    body = document.element.body
    if len(body) > MAX_DOCX_BODY_ELEMENTS:
        raise ExtractionError(f"the DOCX body has {len(body)} paragraphs and tables; the limit is {MAX_DOCX_BODY_ELEMENTS}")
    # python-docx resolves a paragraph WITHOUT an explicit style by scanning every style definition (about 2 ms each): look the
    # default up once. A paragraph with an explicit style still goes through `para.style`, so the result is unchanged.
    from docx.enum.style import WD_STYLE_TYPE
    default_style = document.styles.default(WD_STYLE_TYPE.PARAGRAPH)
    default_style_name = (default_style.name if default_style is not None else "") or ""
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, document)
            xml = child.xml
            if "w:lastRenderedPageBreak" in xml or 'w:type="page"' in xml:
                # break belongs between content; count it before text that follows it
                if para.text.strip():
                    page += 1
            text = clean_text(para.text)
            if not text:
                if 'w:type="page"' in xml:
                    page += 1
                continue
            if para._p.style is None:
                style = default_style_name
            else:
                style = (para.style.name if para.style is not None else "") or ""
            blocks.append(_docx_block(para, style, text, page))
        elif tag == "tbl":
            table = Table(child, document)
            rows: list[list[str]] = []
            for row in table.rows:
                cells: list[str] = []
                seen_ids: set[int] = set()
                for cell in row.cells:
                    if id(cell._tc) in seen_ids:  # merged cells repeat the same underlying cell
                        continue
                    seen_ids.add(id(cell._tc))
                    cells.append(clean_text(cell.text.replace("\n", " ")))
                if any(cells):
                    rows.append(cells)
            if rows:
                blocks.append(Block("table", page=page, rows=rows))
    return Extraction(blocks=blocks, page_count=page)


def _docx_block(para, style: str, text: str, page: int) -> Block:
    lower = style.lower()
    if lower == "title":
        return Block("heading", text, page=page, level=1)
    m = re.match(r"heading\s*(\d)", lower)
    if m:
        return Block("heading", text, page=page, level=int(m.group(1)))
    has_numbering = para._p.pPr is not None and para._p.pPr.numPr is not None
    if lower.startswith("list") or has_numbering:
        ordered = "number" in lower
        if ordered:
            # keep the author's visible numbering if typed; otherwise use a generic marker
            return Block("list_item", text if _LIST_ITEM.match(text) else f"1. {text}", page=page, ordered=True)
        return Block("list_item", f"- {text}" if not _LIST_ITEM.match(text) else text, page=page, ordered=False)
    m = _LIST_ITEM.match(text)
    if m:
        marker, ordered = _normalize_list_marker(m.group("marker"))
        return Block("list_item", f"{marker} {m.group('body').strip()}", page=page, ordered=ordered)
    return Block("paragraph", text, page=page)


# ----------------------------------------------------------------------------- PDF
def _extract_pdf(data: bytes) -> Extraction:
    import pymupdf

    if not data.lstrip().startswith(b"%PDF-"):
        raise ExtractionError("not a valid PDF file (missing %PDF header)")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ExtractionError(f"malformed PDF: {type(exc).__name__}") from exc
    try:
        if doc.needs_pass or doc.is_encrypted:
            raise ExtractionError("PDF is password-protected")
        page_lines: list[list[dict]] = []
        page_tables: list[list[dict]] = []
        for page in doc:
            try:
                lines, tables = _pdf_page_lines(page)
            except Exception as exc:
                raise ExtractionError(f"could not read PDF page {page.number + 1}: {type(exc).__name__}") from exc
            page_lines.append(lines)
            page_tables.append(tables)
        page_count = doc.page_count
        page_heights = [p.rect.height for p in doc]
    finally:
        doc.close()

    drop = _repeated_margin_lines(page_lines, page_heights)
    all_chars = sum(len(ln["text"]) for lines in page_lines for ln in lines if ln["text"] not in drop)
    all_chars += sum(len(c) for tables in page_tables for t in tables for r in t["rows"] for c in r)
    if all_chars < 20:
        raise ExtractionError("no extractable text (scanned PDF? OCR is not supported)")

    body_size = _body_font_size([ln for lines in page_lines for ln in lines if ln["text"] not in drop])
    heading_sizes = sorted(
        {round(ln["size"], 1) for lines in page_lines for ln in lines
         if _is_heading_line(ln, body_size) and ln["text"] not in drop},
        reverse=True,
    )

    blocks: list[Block] = []
    for page_no, (lines, tables) in enumerate(zip(page_lines, page_tables), start=1):
        items: list[tuple[float, str, object]] = []
        for ln in lines:
            if ln["text"] in drop or _is_page_number(ln["text"]):
                continue
            items.append((ln["y0"], "line", ln))
        for t in tables:
            items.append((t["y0"], "table", t))
        items.sort(key=lambda x: x[0])

        para: list[str] = []
        last_y1 = None

        def flush_para() -> None:
            if para:
                blocks.append(Block("paragraph", clean_text(_join_wrapped(para)), page=page_no))
                para.clear()

        for _, kind, obj in items:
            if kind == "table":
                flush_para()
                blocks.append(Block("table", page=page_no, rows=obj["rows"]))
                last_y1 = obj["y1"]
                continue
            ln = obj
            text = ln["text"]
            if _is_heading_line(ln, body_size):
                flush_para()
                level = heading_sizes.index(round(ln["size"], 1)) + 1 if round(ln["size"], 1) in heading_sizes else 2
                # merge consecutive heading lines of the same size (wrapped title)
                if blocks and blocks[-1].kind == "heading" and blocks[-1].page == page_no \
                        and blocks[-1].level == level and last_y1 is not None and ln["y0"] - last_y1 < ln["size"] * 0.8:
                    blocks[-1].text = clean_text(blocks[-1].text + " " + text)
                else:
                    blocks.append(Block("heading", clean_text(text), page=page_no, level=level))
                last_y1 = ln["y1"]
                continue
            m = _LIST_ITEM.match(text)
            gap_break = last_y1 is not None and ln["y0"] - last_y1 > ln["size"] * 0.9
            if m:
                flush_para()
                marker, ordered = _normalize_list_marker(m.group("marker"))
                blocks.append(Block("list_item", clean_text(f"{marker} {m.group('body')}"), page=page_no, ordered=ordered))
            elif blocks and blocks[-1].kind == "list_item" and not para and not gap_break and blocks[-1].page == page_no \
                    and ln["x0"] > 0:
                # wrapped continuation of a list item
                blocks[-1].text = clean_text(_join_wrapped([blocks[-1].text, text]))
            else:
                if gap_break:
                    flush_para()
                para.append(text)
            last_y1 = ln["y1"]
        flush_para()
    return Extraction(blocks=blocks, page_count=page_count)


def _pdf_page_lines(page) -> tuple[list[dict], list[dict]]:
    """Text lines (with font info) outside tables, plus tables, for one page."""
    tables: list[dict] = []
    table_boxes: list[tuple[float, float, float, float]] = []
    try:
        found = page.find_tables()
        for t in found.tables:
            rows = [[clean_text(c or "") for c in row] for row in t.extract()]
            rows = [r for r in rows if any(r)]
            if len(rows) >= 2:
                x0, y0, x1, y1 = t.bbox
                tables.append({"rows": rows, "y0": y0, "y1": y1})
                table_boxes.append((x0, y0, x1, y1))
    except Exception:
        tables, table_boxes = [], []  # table detection is best-effort

    lines: list[dict] = []
    for block in page.get_text("dict").get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
            if not spans:
                continue
            x0, y0, x1, y1 = line["bbox"]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if any(bx0 <= cx <= bx1 and by0 <= cy <= by1 for bx0, by0, bx1, by1 in table_boxes):
                continue
            text = clean_text("".join(s["text"] for s in spans))
            if not text:
                continue
            size = max(s["size"] for s in spans)
            bold = all((s.get("flags", 0) & 16) or "bold" in s.get("font", "").lower() for s in spans)
            lines.append({"text": text, "size": size, "bold": bool(bold), "x0": x0, "y0": y0, "y1": y1})
    return lines, tables


def _body_font_size(lines: list[dict]) -> float:
    weights: Counter[float] = Counter()
    for ln in lines:
        weights[round(ln["size"], 1)] += len(ln["text"])
    return weights.most_common(1)[0][0] if weights else 11.0


def _is_heading_line(ln: dict, body_size: float) -> bool:
    text = ln["text"]
    if len(text) > 120 or text.endswith((".", ",", ";")) or _LIST_ITEM.match(text):
        return False
    if ln["size"] >= body_size * 1.15:
        return True
    return bool(ln["bold"]) and ln["size"] >= body_size and len(text) <= 80 and len(text.split()) <= 12


def _is_page_number(text: str) -> bool:
    return bool(re.fullmatch(r"(?:page\s+)?\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?", text.strip(), re.I))


def _repeated_margin_lines(page_lines: list[list[dict]], heights: list[float]) -> set[str]:
    """Header/footer text: short lines near the page edge that repeat on many pages."""
    n_pages = len(page_lines)
    if n_pages < 3:
        return set()
    seen: Counter[str] = Counter()
    for lines, height in zip(page_lines, heights):
        keys = {
            re.sub(r"\d+", "#", ln["text"])
            for ln in lines
            if len(ln["text"]) <= 100 and (ln["y1"] < height * 0.10 or ln["y0"] > height * 0.90)
        }
        seen.update(keys)
    repeated = {k for k, c in seen.items() if c >= max(3, n_pages // 2)}
    drop: set[str] = set()
    for lines in page_lines:
        for ln in lines:
            if re.sub(r"\d+", "#", ln["text"]) in repeated:
                drop.add(ln["text"])
    return drop


def _join_wrapped(lines: list[str]) -> str:
    out = ""
    for line in lines:
        if not out:
            out = line
        elif out.endswith("-") and line[:1].islower() and len(out) > 1 and out[-2].isalpha():
            out = out[:-1] + line  # de-hyphenate a word wrapped across lines
        else:
            out += " " + line
    return out
