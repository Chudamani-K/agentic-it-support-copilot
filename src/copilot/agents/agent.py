"""CopilotAgent: the entry point. Builds dependencies once and runs one question through the graph.

Memory (Phase 5) is opt-in: pass a `MemoryService` and the agent keeps per-thread history (LangGraph SqliteSaver),
retrieves and writes per-user long-term facts, and understands "what do you remember" / "forget ..." commands.
Without one, `ask()` behaves exactly as in Phase 4.
"""
from __future__ import annotations

import sqlite3
import time
import uuid
from dataclasses import dataclass, field

from copilot.agents.build import build_graph
from copilot.agents.nodes import AgentNodes, build_audit_record
from copilot.audit import write_audit
from copilot.auth import ROLES
from copilot.config import Settings
from copilot.llm.gemini import LLMError, LLMLike
from copilot.memory.conversation import validate_thread_id
from copilot.memory.service import MemoryService
from copilot.retrieval.retriever import HybridRetriever
from copilot.tools.tavily import SearchLike

# what a memory-command turn leaves in the thread history: no fact text, so "forget" does not re-store it
_COMMAND_PLACEHOLDERS = [("user", "[memory command]"), ("assistant", "[memory command handled]")]


@dataclass
class AgentResult:
    request_id: str
    answer: str
    outcome: str                      # answered | abstained | refused
    citations: list[dict]
    abstain_reason: str | None
    trace: list[dict]
    usage: dict = field(default_factory=dict)
    memory_used: int = 0              # remembered facts that were put into a prompt (counts only)
    memory_written: int = 0           # facts added, superseded or deleted this turn
    memory_action: str | None = None
    models: list[str] = field(default_factory=list)    # the models that actually served this request's LLM calls


class CopilotAgent:
    def __init__(self, conn: sqlite3.Connection, retriever: HybridRetriever, llm: LLMLike,
                 search: SearchLike | None, settings: Settings, memory: MemoryService | None = None) -> None:
        self.conn, self.settings, self.memory = conn, settings, memory
        self.nodes = AgentNodes(conn, retriever, llm, search, settings, memory)
        self.graph = build_graph(self.nodes)

    def ask(self, question: str, *, user_id: str, role: str, department: str,
            thread_id: str | None = None, request_id: str | None = None) -> AgentResult:
        """`user_id`, `role` and `department` are the AUTHENTICATED caller's. They scope every retrieval and every memory
        read or write, and nothing in `question` can change them. `thread_id` (optional, with memory enabled) names a
        conversation; the stored thread is keyed by user_id AND thread_id, so another user's thread id selects nothing."""
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}")
        if not question or not question.strip():
            raise ValueError("question must not be empty")
        history: list[dict] = []
        if self.memory is not None and thread_id is not None:
            thread_id = validate_thread_id(thread_id)
            history = self.memory.conversations.history(user_id, thread_id)     # ThreadAccessError if not this user's
        # `request_id`: a caller that already has one (the HTTP API uses its per-request id) can make the audit row, the
        # response and its error body share it; otherwise a fresh one is made
        state = {"request_id": request_id or uuid.uuid4().hex[:16], "user_id": user_id, "user_role": role, "department": department,
                 "thread_id": thread_id, "original_query": question.strip()[:2000], "started_at": time.perf_counter(),
                 "history": history, "trace": [], "usage": []}
        if self.memory is not None:
            state.update(memory_used=0, memory_written=0)
        last = dict(state)
        try:
            for snapshot in self.graph.stream(state, stream_mode="values"):
                last = snapshot
        except LLMError as exc:               # no fallback answer: record the failure, then surface the typed error
            last.setdefault("trace", []).append({"node": "error", "duration_ms": 0, "summary": {"code": exc.code}})
            write_audit(self.conn, build_audit_record(last, error=f"{exc.code}: {exc}"),
                        self.settings.audit_store_query_text)
            raise
        if self.memory is not None and thread_id is not None:     # only a finished turn reaches the thread history
            command = last.get("classification", {}).get("route") == "memory_command"
            self.memory.conversations.append(
                user_id, thread_id,
                _COMMAND_PLACEHOLDERS if command else [("user", question.strip()[:2000]), ("assistant", last["answer"])],
                last["request_id"])
        usage = last.get("usage", [])
        return AgentResult(
            request_id=last["request_id"], answer=last["answer"], outcome=last["outcome"],
            citations=last.get("citations", []), abstain_reason=last.get("abstain_reason"), trace=last["trace"],
            usage={"llm_calls": len(usage), "input_tokens": sum(u["input_tokens"] for u in usage),
                   "output_tokens": sum(u["output_tokens"] for u in usage)},
            memory_used=last.get("memory_used", 0) or 0, memory_written=last.get("memory_written", 0) or 0,
            memory_action=last.get("memory_action"), models=sorted({u["model"] for u in usage if u.get("model")}))
