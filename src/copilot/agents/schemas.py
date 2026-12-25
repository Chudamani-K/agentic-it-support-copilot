"""Structured outputs requested from Gemini (response_schema). Kept deliberately small and flat."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Route = Literal["internal_it", "external_current", "both", "unrelated", "sensitive"]


class ClassifyOut(BaseModel):
    route: Route
    memory_query: bool = False
    reason: str = ""
    standalone_query: str = ""          # follow-up questions only (Phase 5): the question rewritten to stand alone


class SupportedPoint(BaseModel):
    point: str
    chunk_ids: list[str] = Field(default_factory=list)


class GradeOut(BaseModel):
    verdict: Literal["sufficient", "partial", "insufficient"]
    supported: list[SupportedPoint] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    outdated: bool = False
    missing_is_public_product_knowledge: bool = False
    company_specific_policy: bool = False


class RewriteOut(BaseModel):
    query: str
    reason: str = ""


class ExternalItemGrade(BaseModel):
    id: str
    accept: bool
    reason: str = ""


class ExternalGradeOut(BaseModel):
    results: list[ExternalItemGrade] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)


class AnswerOut(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)
    used_internal: bool = False
    used_external: bool = False
    # Memory-only questions (Phase 5): true when the saved facts do not contain what was asked. The agent then replies with a
    # FIXED message and ignores `answer`; it is honoured only if the answer cites nothing. Ignored on every other path.
    nothing_saved: bool = False


class ValidateOut(BaseModel):
    passed: bool
    issues: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)


# ---- long-term memory extraction (Phase 5). The model only PROPOSES; copilot.memory.rules decides what is stored. ----
MemoryCategory = Literal["name", "device_os", "device", "tools", "preference", "past_issue", "language"]


class MemoryFact(BaseModel):
    category: MemoryCategory
    text: str                            # short neutral statement, e.g. "Uses a MacBook Pro running macOS 14"
    quote: str                           # the user's own words that support it (checked against the message)
    replaces_id: int | None = None       # id from <known_facts> when this corrects one of them


class MemoryExtractOut(BaseModel):
    facts: list[MemoryFact] = Field(default_factory=list)
