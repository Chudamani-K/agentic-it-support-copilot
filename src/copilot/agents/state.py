"""Graph state. `trace` and `usage` accumulate (list reducers); every other key is overwritten by the node that sets it.

`trace` is the ONLY source of the decision trace shown to users: every node appends exactly what it did.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    # request (set once)
    request_id: str
    user_id: str
    user_role: str
    department: str
    thread_id: str | None
    original_query: str
    started_at: float
    # memory (Phase 5; absent when the agent has no MemoryService)
    history: list[dict]                        # recent thread messages [{role, content}] for the prompts
    resolved_query: str                        # follow-up rewritten to stand alone by the classifier (else absent)
    command_handled: bool                      # a memory command (list/forget) answered this turn
    nothing_saved: bool                        # memory-only answer accepted as "I have nothing saved about that"
    memories: list[dict]                       # retrieved facts [{id: 'M1', memory_id, category, text}]
    memory_used: int                           # facts put into an answer prompt (a count, never values)
    memory_written: int                        # facts added, superseded or deleted this turn
    memory_action: str | None                  # audit label: list | forget | extract:add=1 | extract_skipped:why ...
    # routing
    active_query: str
    classification: dict[str, Any]            # {route, memory_query, reason, credential_rule}
    rewrites: list[str]
    rewrite_count: int
    # private retrieval and grading
    private_evidence: list[dict]               # {id, chunk_id, document, section, page, text, flagged, access_level, ...}
    retrieval: dict[str, Any]                  # {mode, final_ids, stage_ms}
    private_grade: dict[str, Any]
    # external
    external_decision: dict[str, Any]          # {allowed, reason}
    external_query: dict[str, Any]             # {query, removed, blocked, reason}
    external_results: list[dict]
    external_grade: dict[str, Any]
    external_error: str | None
    # answer and validation
    answer: str
    citations: list[dict]
    validation: dict[str, Any]
    correction_count: int
    correction_issues: list[str]
    abstain_reason: str | None
    outcome: str                               # answered | abstained | refused
    # accumulators
    trace: Annotated[list[dict], operator.add]
    usage: Annotated[list[dict], operator.add]
