"""Audit log: one row per chat request, written by the graph's last node (and on errors).

Rows hold ids, decisions, counts and a redacted, truncated copy of the question. They never hold document
text, memory values or secrets (docs/PHASE1_ARCHITECTURE.md §9).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field

from copilot.db import transaction, utc_now
from copilot.secrets import redact_secrets

_QUERY_LIMIT = 200


@dataclass
class AuditRecord:
    request_id: str
    user_id: str
    outcome: str                         # answered | abstained | refused | error
    role: str | None = None
    department: str | None = None
    thread_id: str | None = None
    query: str = ""
    route: str | None = None
    credential_rule: str | None = None
    retrieval_mode: str | None = None
    grade_verdict: str | None = None
    rewrite_count: int | None = None
    external_decision: str | None = None
    external_query_sanitized: str | None = None
    validation_result: str | None = None
    correction_count: int | None = None
    abstain_reason: str | None = None
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    error: str | None = None
    trace: list[dict] = field(default_factory=list)
    memory_used: int | None = None          # remembered facts put into the prompt (a count, never the values)
    memory_written: int | None = None       # facts added or superseded this turn
    memory_action: str | None = None        # list | forget:N | extract | extract_skipped:why | extract_error:code


def audit_query_text(query: str, store_text: bool) -> str:
    redacted, _ = redact_secrets(query)
    if store_text:
        return redacted[:_QUERY_LIMIT]
    return f"sha256:{hashlib.sha256(query.encode()).hexdigest()[:16]} len={len(query)}"


def write_audit(conn: sqlite3.Connection, rec: AuditRecord, store_query_text: bool = True) -> None:
    with transaction(conn):
        conn.execute(
            "INSERT OR REPLACE INTO audit_log (request_id, user_id, role, department, thread_id, created_at, query_text, "
            "route, credential_rule, retrieval_mode, grade_verdict, rewrite_count, external_decision, "
            "external_query_sanitized, validation_result, correction_count, outcome, abstain_reason, llm_calls, "
            "input_tokens, output_tokens, latency_ms, error, trace_json, memory_used, memory_written, memory_action) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (rec.request_id, rec.user_id, rec.role, rec.department, rec.thread_id, utc_now(),
             audit_query_text(rec.query, store_query_text), rec.route, rec.credential_rule, rec.retrieval_mode,
             rec.grade_verdict, rec.rewrite_count, rec.external_decision, rec.external_query_sanitized,
             rec.validation_result, rec.correction_count, rec.outcome, rec.abstain_reason, rec.llm_calls,
             rec.input_tokens, rec.output_tokens, rec.latency_ms,
             None if rec.error is None else redact_secrets(rec.error)[0][:500],
             json.dumps(rec.trace, default=str), rec.memory_used, rec.memory_written,
             None if rec.memory_action is None else redact_secrets(rec.memory_action)[0][:80]))
