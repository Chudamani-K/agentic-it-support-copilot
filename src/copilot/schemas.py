"""Small data types shared by the ingestion code."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

BlockKind = Literal["heading", "paragraph", "list_item", "table"]

ACCESS_LEVELS = ("public", "internal", "confidential")
FILE_TYPES = ("pdf", "docx", "txt")


@dataclass
class Block:
    """One structural unit extracted from a document."""

    kind: BlockKind
    text: str = ""                       # heading/paragraph/list text (tables: empty, see rows)
    page: int | None = None              # 1-based; None when the format has no pages
    level: int = 0                       # heading level (1 = top)
    ordered: bool = False                # list items: True for numbered steps
    rows: list[list[str]] = field(default_factory=list)  # tables only


@dataclass
class Extraction:
    blocks: list[Block]
    page_count: int | None


@dataclass
class Chunk:
    chunk_index: int
    text: str                            # includes the "Document › Section" context header
    token_count: int
    page_number: int | None
    section_title: str
    flagged_injection: bool = False
    secrets_redacted: int = 0
