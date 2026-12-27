"""Test doubles for the memory tests. Like agent_helpers, these exercise CONTROL FLOW and safety rules (isolation, deletion, what is
stored, what reaches a prompt); the 'LLM' says whatever the test scripts. What the real model extracts or answers is only
judged by the live check."""
from __future__ import annotations

from agent_helpers import AgentWorld, ScriptedLLM, answer, classify, grade, valid
from copilot.agents.agent import CopilotAgent
from copilot.agents.schemas import MemoryExtractOut, MemoryFact
from copilot.db import utc_now
from copilot.memory.service import MemoryService
from copilot.retrieval.retriever import HybridRetriever
from rhelpers import FakeReranker


def extract(*facts: MemoryFact) -> MemoryExtractOut:
    return MemoryExtractOut(facts=list(facts))


def fact(category: str, text: str, quote: str, replaces_id: int | None = None) -> MemoryFact:
    return MemoryFact(category=category, text=text, quote=quote, replaces_id=replaces_id)


def mem_llm(**script) -> ScriptedLLM:
    """A scripted LLM for a normal VPN-question turn; the test adds or overrides tasks."""
    base = dict(classify=[classify()], grade_private=[grade()], generate_answer=[answer()], validate=[valid()],
                memory_extract=[extract()])
    base.update(script)
    return ScriptedLLM(**base)


class MemoryWorld(AgentWorld):
    """AgentWorld whose agent has a MemoryService. `restart()` reopens every database like a new process."""

    def __init__(self, tmp_path, llm, search=None, **overrides):
        overrides.setdefault("checkpoints_db_path", tmp_path / "data" / "checkpoints.db")
        super().__init__(tmp_path, llm, search, **overrides)
        self._wire()

    def _wire(self):
        s = self.env.settings
        self.memory = MemoryService(self.env.conn, self.llm, s, checkpoints_path=s.checkpoints_db)
        self.store = self.memory.store
        self.agent = CopilotAgent(self.env.conn, self.retriever, self.llm, self.search, s, memory=self.memory)

    def restart(self):
        self.memory.close()
        self.env.restart()
        self.retriever = HybridRetriever(self.env.conn, self.env.embedder, self.env.store, self.env.settings, FakeReranker())
        self._wire()

    def insert_raw_memory(self, user_id, category, text, status="active"):
        """Write a row straight into user_memories, bypassing every rule (simulates a tampered or legacy database)."""
        now = utc_now()
        self.env.conn.execute(
            "INSERT INTO user_memories (user_id, category, text, status, created_at, updated_at) VALUES (?,?,?,?,?,?)",
            (user_id, category, text, status, now, now))

    def audit(self, result) -> dict:
        return dict(self.env.conn.execute("SELECT * FROM audit_log WHERE request_id = ?", (result.request_id,)).fetchone())

    def memory_tables(self) -> str:
        """user_memories and user_memory_history only (what 'forget' must leave free of the forgotten text)."""
        return "\n".join(str(tuple(r)) for t in ("user_memories", "user_memory_history")
                         for r in self.env.conn.execute(f"SELECT * FROM {t}"))

    def active_texts(self, user_id):
        return [m.text for m in self.store.active(user_id)]

    def db_dump(self) -> str:
        """Every table of app.db as one string, for 'this text is nowhere' assertions."""
        out = []
        for (name,) in self.env.conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            for row in self.env.conn.execute(f'SELECT * FROM "{name}"'):
                out.append(str(tuple(row)))
        return "\n".join(out)

    def checkpoint_bytes(self) -> bytes:
        self.memory.conversations.conn.commit()
        return self.env.settings.checkpoints_db.read_bytes() if self.env.settings.checkpoints_db.exists() else b""
