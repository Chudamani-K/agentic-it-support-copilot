"""MemoryService: the one object the agent talks to for memory (long-term facts, commands, thread history).

    store          MemoryStore       per-user facts in app.db (user_memories)
    extractor      MemoryExtractor   proposes facts after an answered turn; rules and the store decide
    conversations  ConversationStore recent messages of a thread (LangGraph SqliteSaver, checkpoints.db)

Every method takes the authenticated `user_id`. Nothing here ever reads a user id out of a message.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from copilot.config import Settings
from copilot.llm.gemini import LLMLike
from copilot.memory import commands, rules
from copilot.memory.conversation import ConversationStore
from copilot.memory.extract import ExtractionOutcome, MemoryExtractor
from copilot.memory.store import Memory, MemoryStore

# how much a fact is worth when the question shares no words with it: profile facts help any answer, old issues do not
_PROFILE_WEIGHT = {"device_os": 2, "device": 2, "preference": 2, "language": 2, "name": 1, "tools": 1, "past_issue": 0}


@dataclass
class Retrieval:
    items: list[dict] = field(default_factory=list)     # [{id: 'M1', memory_id, category, text}] in prompt order
    considered: int = 0                                  # the user's active facts
    dropped_unsafe: int = 0                              # active rows that failed the text rules and were not used


class MemoryService:
    def __init__(self, conn: sqlite3.Connection, llm: LLMLike, settings: Settings,
                 conversations: ConversationStore | None = None, checkpoints_path: Path | str | None = None) -> None:
        self.settings = settings
        self.store = MemoryStore(conn, settings.memory_max_per_user, settings.memory_fact_max_chars)
        self.extractor = MemoryExtractor(self.store, llm, settings.memory_fact_max_chars)
        self.conversations = conversations or ConversationStore(
            checkpoints_path or settings.checkpoints_db,
            window=settings.history_window_messages, store_cap=settings.history_store_cap)

    # ------------------------------------------------------------------ commands (no LLM)
    @staticmethod
    def parse_command(text: str) -> commands.Command | None:
        return commands.parse(text)

    def run_command(self, user_id: str, cmd: commands.Command, request_id: str | None = None) -> commands.CommandResult:
        return commands.execute(self.store, user_id, cmd, request_id)

    # ------------------------------------------------------------------ retrieval at the start of a turn
    def retrieve(self, user_id: str, question: str) -> Retrieval:
        """A small, relevant, safe selection of THIS user's active facts: keyword overlap with the question, then a
        per-category weight, then recency. No embeddings. Rows that fail the text rules are skipped (defense in depth)."""
        limit = self.settings.memory_max_prompt_items
        active = self.store.active(user_id)                      # most recently updated first
        out = Retrieval(considered=len(active))
        scored: list[tuple[int, int, Memory]] = []
        for rank, m in enumerate(active):
            if rules.check_fact_text(m.text, 10_000):
                out.dropped_unsafe += 1
                continue
            hits = rules.overlap(question, m.text) + (1 if rules.category_hinted(question, m.category) else 0)
            if m.category == "past_issue" and not hits:
                continue
            scored.append((hits * 3 + _PROFILE_WEIGHT.get(m.category, 0), -rank, m))
        scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
        for i, (_, _, m) in enumerate(scored[:limit], start=1):
            out.items.append({"id": f"M{i}", "memory_id": m.memory_id, "category": m.category, "text": m.text})
        return out

    # ------------------------------------------------------------------ write after an answered turn
    def write_after_turn(self, user_id: str, message: str, *, request_id: str | None = None,
                         thread_id: str | None = None) -> ExtractionOutcome:
        return self.extractor.run(user_id, message, request_id=request_id, thread_id=thread_id)

    # ------------------------------------------------------------------ for callers that list a user's own facts
    def facts(self, user_id: str) -> list[Memory]:
        return commands.numbered(self.store, user_id)

    def close(self) -> None:
        self.conversations.close()
