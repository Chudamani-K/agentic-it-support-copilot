"""Short-term memory: the recent messages of one conversation thread, kept in a LangGraph SQLite checkpoint.

Storage: `data/checkpoints.db` (its own file, owned by LangGraph's `SqliteSaver`; app.db is not touched). A tiny
LangGraph graph (START -> commit -> END) carries the state `{owner, messages}`; the checkpointer persists it under a
thread key, so a thread survives a process restart.

Isolation: the checkpoint key is derived from BOTH the authenticated `user_id` and the caller-chosen `thread_id`
(a hash, so ids cannot be crafted to collide: user "a" + thread "b:c" differs from user "a:b" + thread "c"). A thread
id alone never selects a checkpoint. The owner is also stored in the state and checked on every read and write, so a
key collision or a tampered database still cannot hand one user another user's messages.

What is stored: only redacted, truncated message text (the user's message and the assistant's final reply), capped to the
last `history_store_cap` messages. Raw questions, evidence and traces are never put in the checkpoint. The prompts see
only the last `history_window_messages` of them.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from copilot.db import utc_now
from copilot.secrets import redact_secrets

_THREAD_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_MESSAGE_LIMIT = 1500


class ThreadAccessError(PermissionError):
    """The thread belongs to another user."""


def validate_thread_id(thread_id: str) -> str:
    if not isinstance(thread_id, str) or not _THREAD_ID.match(thread_id):
        raise ValueError("thread_id must be 1-64 characters: letters, digits, '.', '_', ':' or '-', starting with a letter or digit")
    return thread_id


def thread_key(user_id: str, thread_id: str) -> str:
    digest = hashlib.sha256(json.dumps([user_id, thread_id]).encode("utf-8")).hexdigest()[:40]
    return f"thread-{digest}"


class ConversationStore:
    def __init__(self, path: Path | str, *, window: int = 10, store_cap: int = 100) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.window, self.store_cap = window, store_cap
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.execute("PRAGMA busy_timeout = 5000")
        self.saver = SqliteSaver(self.conn)
        cap = store_cap

        def keep_last(old: list[dict] | None, new: list[dict] | None) -> list[dict]:
            return ((old or []) + list(new or []))[-cap:]

        # functional TypedDict: its annotations are evaluated now (keep_last is local), unlike a class body under
        # `from __future__ import annotations`
        State = TypedDict("State", {"owner": str, "messages": Annotated[list, keep_last]}, total=False)

        def commit(state) -> dict:                    # the checkpoint is written after this node; nothing to compute
            return {}

        g = StateGraph(State)
        g.add_node("commit", commit)
        g.add_edge(START, "commit")
        g.add_edge("commit", END)
        self.graph = g.compile(checkpointer=self.saver)

    # ------------------------------------------------------------------ reads
    def _state(self, user_id: str, thread_id: str) -> tuple[dict, dict]:
        cfg = {"configurable": {"thread_id": thread_key(user_id, validate_thread_id(thread_id))}}
        values = dict(self.graph.get_state(cfg).values or {})
        owner = values.get("owner")
        if owner is not None and owner != user_id:
            raise ThreadAccessError("this conversation thread belongs to another user")
        return cfg, values

    def history(self, user_id: str, thread_id: str) -> list[dict]:
        """The most recent messages for the prompts: [{role, content}], oldest first, at most `window`."""
        _, values = self._state(user_id, thread_id)
        if self.window <= 0:
            return []
        return [{"role": m["role"], "content": m["content"]} for m in values.get("messages", [])[-self.window:]]

    def message_count(self, user_id: str, thread_id: str) -> int:
        return len(self._state(user_id, thread_id)[1].get("messages", []))

    # ------------------------------------------------------------------ writes
    def append(self, user_id: str, thread_id: str, messages: list[tuple[str, str]], request_id: str | None = None) -> None:
        """Add (role, content) pairs. Text is redacted and truncated here, whatever the caller passed."""
        cfg, _ = self._state(user_id, thread_id)               # also enforces ownership
        now = utc_now()
        clean = [{"role": "assistant" if role == "assistant" else "user",
                  "content": redact_secrets(" ".join(str(text).split()))[0][:_MESSAGE_LIMIT],
                  "request_id": request_id, "at": now} for role, text in messages]
        self.graph.invoke({"owner": user_id, "messages": clean}, cfg)

    def close(self) -> None:
        self.conn.close()
