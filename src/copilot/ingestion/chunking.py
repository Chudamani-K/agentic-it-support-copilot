"""Structure-aware chunking with recursive token-based splitting and controlled overlap.

Split priority: headings -> sections -> paragraphs/list items/table rows -> sentences -> tokens.
Numbered procedures and tables are kept whole whenever they fit. Every chunk starts with a
context header "Document › Heading › Subheading" so the embedding, BM25 and the LLM all see
where the text came from. Token counts come from a `count_tokens` function supplied by the
caller (the embedding model's tokenizer in production), so chunk sizes match what the
embedder actually reads.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from copilot.schemas import Block, Chunk

TokenCounter = Callable[[str], int]

SECTION_SEP = " › "
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_PIECE_SEP_TOKENS = 2  # allowance for the blank line between pieces


@dataclass
class _Piece:
    """A span of text that is packed into chunks as a whole (or is itself a split fragment)."""

    text: str
    tokens: int
    page: int | None
    atomic: bool = True  # True: a whole original unit (eligible as overlap carry-over)


@dataclass
class _Unit:
    kind: str                      # paragraph | list | table
    page: int | None
    text: str = ""                 # paragraph text
    items: list[str] | None = None  # list items (marker included)
    rows: list[list[str]] | None = None


def chunk_blocks(
    blocks: list[Block],
    document_name: str,
    count_tokens: TokenCounter,
    chunk_size: int = 256,
    overlap: int = 40,
    min_chunk_tokens: int = 40,
) -> list[Chunk]:
    if overlap >= chunk_size // 2:
        raise ValueError("overlap must be smaller than half of chunk_size")

    chunks: list[Chunk] = []
    for path, units in _sections(blocks):
        header = f"{document_name}{SECTION_SEP}{path}" if path else document_name
        header_tokens = count_tokens(header) + 1
        budget = max(chunk_size - header_tokens, 24)
        pieces_per_chunk = _pack(units, budget, overlap, count_tokens)
        section_chunks: list[tuple[list[_Piece], str]] = []
        for pieces in pieces_per_chunk:
            body = "\n\n".join(p.text for p in pieces)
            section_chunks.append((pieces, body))

        # merge a tiny trailing chunk into its predecessor when it still fits
        if len(section_chunks) >= 2:
            last_pieces, last_body = section_chunks[-1]
            if count_tokens(last_body) + header_tokens < min_chunk_tokens:
                prev_pieces, prev_body = section_chunks[-2]
                merged_body = prev_body + "\n\n" + last_body
                if count_tokens(merged_body) + header_tokens <= chunk_size:
                    section_chunks[-2:] = [(prev_pieces + last_pieces, merged_body)]

        for pieces, body in section_chunks:
            text = f"{header}\n{body}"
            page = next((p.page for p in pieces if p.page is not None), None)
            chunks.append(
                Chunk(
                    chunk_index=len(chunks),
                    text=text,
                    token_count=count_tokens(text),
                    page_number=page,
                    section_title=path,
                )
            )
    return chunks


# ----------------------------------------------------------------------------- sections
def _sections(blocks: list[Block]) -> list[tuple[str, list[_Unit]]]:
    """Group content blocks under the heading path that governs them."""
    stack: list[tuple[int, str]] = []
    sections: list[tuple[str, list[_Unit]]] = []
    current: list[_Unit] = []
    current_path = ""
    pending_items: list[Block] = []

    def flush_items() -> None:
        if pending_items:
            current.append(_Unit("list", pending_items[0].page, items=[b.text for b in pending_items]))
            pending_items.clear()

    def close_section() -> None:
        flush_items()
        if current:
            sections.append((current_path, list(current)))
            current.clear()

    for block in blocks:
        if block.kind == "heading":
            close_section()
            level = max(block.level, 1)
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, block.text))
            current_path = SECTION_SEP.join(t for _, t in stack)
        elif block.kind == "list_item":
            if pending_items and pending_items[-1].ordered != block.ordered:
                flush_items()
            pending_items.append(block)
        else:
            flush_items()
            if block.kind == "table":
                current.append(_Unit("table", block.page, rows=block.rows))
            else:
                current.append(_Unit("paragraph", block.page, text=block.text))
    close_section()
    return sections


# ----------------------------------------------------------------------------- packing
def _pack(units: list[_Unit], budget: int, overlap: int, count: TokenCounter) -> list[list[_Piece]]:
    chunks: list[list[_Piece]] = []
    current: list[_Piece] = []
    used = 0

    def flush() -> list[_Piece]:
        nonlocal current, used
        done = current
        if done:
            chunks.append(done)
        current, used = [], 0
        return done

    for unit in units:
        for piece in _split_unit(unit, budget, overlap, count):
            cost = piece.tokens + (_PIECE_SEP_TOKENS if current else 0)
            if used + cost <= budget:
                current.append(piece)
                used += cost
                continue
            previous = flush()
            carry = _carry_over(previous, overlap) if piece.atomic else []
            carried_tokens = sum(p.tokens + _PIECE_SEP_TOKENS for p in carry)
            if carry and carried_tokens + piece.tokens + _PIECE_SEP_TOKENS <= budget:
                current = list(carry)
                used = carried_tokens - _PIECE_SEP_TOKENS
                used += piece.tokens + _PIECE_SEP_TOKENS
            else:
                current, used = [], piece.tokens
            current.append(piece)
    flush()
    return chunks


def _carry_over(previous: list[_Piece], overlap: int) -> list[_Piece]:
    """Trailing whole pieces (at most `overlap` tokens) repeated at the start of the next chunk."""
    if overlap <= 0:
        return []
    carry: list[_Piece] = []
    total = 0
    for piece in reversed(previous):
        if not piece.atomic or total + piece.tokens > overlap:
            break
        carry.insert(0, piece)
        total += piece.tokens + _PIECE_SEP_TOKENS
    return carry


# ----------------------------------------------------------------------------- splitting
def _split_unit(unit: _Unit, budget: int, overlap: int, count: TokenCounter) -> list[_Piece]:
    if unit.kind == "paragraph":
        return _split_text(unit.text, unit.page, budget, overlap, count)
    if unit.kind == "list":
        return _split_list(unit, budget, overlap, count)
    return _split_table(unit, budget, overlap, count)


def _split_text(text: str, page: int | None, budget: int, overlap: int, count: TokenCounter) -> list[_Piece]:
    tokens = count(text)
    if tokens <= budget:
        return [_Piece(text, tokens, page)]
    sentences = [s for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    # sentences that are still too long are cut by tokens
    fragments: list[tuple[str, int]] = []
    for sentence in sentences:
        n = count(sentence)
        if n <= budget:
            fragments.append((sentence, n))
        else:
            fragments.extend(_split_by_tokens(sentence, budget, overlap, count))
    return _pack_fragments(fragments, page, budget, overlap)


def _pack_fragments(fragments: list[tuple[str, int]], page: int | None, budget: int, overlap: int) -> list[_Piece]:
    """Greedy packing of sentence-like fragments, repeating trailing sentences as overlap."""
    pieces: list[_Piece] = []
    buf: list[tuple[str, int]] = []
    used = 0
    for text, n in fragments:
        if buf and used + n + 1 > budget:
            pieces.append(_Piece(" ".join(t for t, _ in buf), used, page, atomic=False))
            carry: list[tuple[str, int]] = []
            total = 0
            for t, k in reversed(buf):
                if total + k > overlap:
                    break
                carry.insert(0, (t, k))
                total += k + 1
            if total + n + 1 > budget:
                carry, total = [], 0
            buf = list(carry)
            used = sum(k for _, k in buf) + max(len(buf) - 1, 0)
        buf.append((text, n))
        used += n + (1 if len(buf) > 1 else 0)
    if buf:
        pieces.append(_Piece(" ".join(t for t, _ in buf), used, page, atomic=len(pieces) == 0))
    return pieces


def _split_by_tokens(text: str, budget: int, overlap: int, count: TokenCounter) -> list[tuple[str, int]]:
    """Last resort: split on whitespace into windows of at most `budget` tokens with token overlap."""
    words = text.split()
    sizes = [count(w) for w in words]
    out: list[tuple[str, int]] = []
    i = 0
    while i < len(words):
        if sizes[i] > budget:  # a single "word" (e.g. a long base64 string) larger than a chunk
            for part in _split_long_word(words[i], budget, count):
                out.append((part, count(part)))
            i += 1
            continue
        j, total = i, 0
        while j < len(words) and sizes[j] <= budget and total + sizes[j] <= budget:
            total += sizes[j]
            j += 1
        out.append((" ".join(words[i:j]), total))
        if j >= len(words):
            break
        # step back so the next window repeats up to `overlap` trailing tokens
        k, back = j, 0
        while k > i + 1 and back + sizes[k - 1] <= overlap:
            k -= 1
            back += sizes[k]
        i = k if k > i else j
    return out


def _split_long_word(word: str, budget: int, count: TokenCounter) -> list[str]:
    parts: list[str] = []
    rest = word
    while rest:
        lo, hi = 1, len(rest)
        while lo < hi:  # largest prefix that fits
            mid = (lo + hi + 1) // 2
            if count(rest[:mid]) <= budget:
                lo = mid
            else:
                hi = mid - 1
        parts.append(rest[:lo])
        rest = rest[lo:]
    return parts


def _split_list(unit: _Unit, budget: int, overlap: int, count: TokenCounter) -> list[_Piece]:
    assert unit.items is not None
    texts = unit.items
    sizes = [count(t) + (1 if i else 0) for i, t in enumerate(texts)]
    if sum(sizes) <= budget:
        return [_Piece("\n".join(texts), sum(sizes), unit.page)]

    pieces: list[_Piece] = []
    buf: list[str] = []
    buf_sizes: list[int] = []

    def emit(atomic: bool) -> None:
        if buf:
            pieces.append(_Piece("\n".join(buf), sum(buf_sizes), unit.page, atomic=atomic))

    for text in texts:
        n = count(text)
        if n > budget:  # one very long step: split it like a paragraph
            emit(False)
            buf.clear(); buf_sizes.clear()
            pieces.extend(
                _Piece(p.text, p.tokens, unit.page, atomic=False)
                for p in _split_text(text, unit.page, budget, overlap, count)
            )
            continue
        extra = n + (1 if buf else 0)
        if buf and sum(buf_sizes) + extra > budget:
            emit(False)
            # carry trailing steps (up to `overlap` tokens) so context is not lost
            keep: list[str] = []
            keep_sizes: list[int] = []
            total = 0
            for t, s in zip(reversed(buf), reversed(buf_sizes)):
                if total + s > overlap:
                    break
                keep.insert(0, t)
                keep_sizes.insert(0, s)
                total += s
            if total + n + 1 > budget:
                keep, keep_sizes = [], []
            buf, buf_sizes = keep, keep_sizes
            extra = n + (1 if buf else 0)
        buf.append(text)
        buf_sizes.append(extra)
    emit(False)
    return pieces


def _render_row(row: list[str]) -> str:
    return " | ".join(row)


def _split_table(unit: _Unit, budget: int, overlap: int, count: TokenCounter) -> list[_Piece]:
    assert unit.rows is not None
    rows = unit.rows
    rendered = [_render_row(r) for r in rows]
    sizes = [count(r) + 1 for r in rendered]
    if sum(sizes) <= budget:
        return [_Piece("\n".join(rendered), sum(sizes), unit.page)]

    header, header_size = rendered[0], sizes[0]
    pieces: list[_Piece] = []
    buf: list[str] = []
    used = 0
    for text, size in zip(rendered[1:], sizes[1:]):
        if header_size + size > budget:  # a single huge row: treat its text like a paragraph
            if buf:
                pieces.append(_Piece("\n".join([header] + buf), used + header_size, unit.page, atomic=False))
                buf, used = [], 0
            pieces.extend(
                _Piece(p.text, p.tokens, unit.page, atomic=False)
                for p in _split_text(text, unit.page, budget, overlap, count)
            )
            continue
        if buf and header_size + used + size > budget:
            pieces.append(_Piece("\n".join([header] + buf), used + header_size, unit.page, atomic=False))
            buf, used = [], 0
        buf.append(text)
        used += size
    if buf:
        pieces.append(_Piece("\n".join([header] + buf), used + header_size, unit.page, atomic=False))
    return pieces
