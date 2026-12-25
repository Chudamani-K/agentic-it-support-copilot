"""Long-term per-user facts in app.db (`user_memories`, `user_memory_history`; migration 3).

Isolation rule: EVERY statement here is scoped by `user_id`, and `user_id` is whatever the authenticated caller passed to
`CopilotAgent.ask`. It is never parsed from a message. A user cannot name another user's row, because every method takes
the caller's id and the row id only matches inside that user's rows.

Safety rule: `add` applies `rules.check_fact_text` itself, so no caller can store a credential, an instruction, a contact
detail or an over-long text, whatever the extractor or a test passes in.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from copilot.db import transaction, utc_now
from copilot.memory import rules


class UnsafeMemory(ValueError):
    """The text may not be stored (credential, instruction, contact detail, too long, ...). `reason` is a short code."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class MemoryLimitReached(RuntimeError):
    """The user already has the maximum number of active facts."""


@dataclass(frozen=True)
class Memory:
    memory_id: int
    user_id: str
    category: str
    text: str
    status: str
    created_at: str
    updated_at: str
    source_thread_id: str | None = None
    source_request_id: str | None = None


@dataclass
class AddResult:
    memory: Memory | None            # the stored (or already existing) fact; None when nothing was stored
    superseded: list[int]            # ids that this fact replaced
    duplicate: bool = False


def _row(r: sqlite3.Row) -> Memory:
    return Memory(r["memory_id"], r["user_id"], r["category"], r["text"], r["status"], r["created_at"], r["updated_at"],
                  r["source_thread_id"], r["source_request_id"])


class MemoryStore:
    def __init__(self, conn: sqlite3.Connection, max_per_user: int = 50, max_chars: int = 200) -> None:
        self.conn, self.max_per_user, self.max_chars = conn, max_per_user, max_chars

    # ------------------------------------------------------------------ reads (always scoped)
    def active(self, user_id: str) -> list[Memory]:
        rows = self.conn.execute(
            "SELECT * FROM user_memories WHERE user_id = ? AND status = 'active' ORDER BY updated_at DESC, memory_id DESC",
            (user_id,)).fetchall()
        return [_row(r) for r in rows]

    def get(self, user_id: str, memory_id: int) -> Memory | None:
        r = self.conn.execute("SELECT * FROM user_memories WHERE user_id = ? AND memory_id = ?",
                              (user_id, int(memory_id))).fetchone()
        return _row(r) if r else None

    def history(self, user_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT memory_id, action, old_text, new_text, request_id, changed_at FROM user_memory_history "
            "WHERE user_id = ? ORDER BY id", (user_id,)).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ writes (always scoped)
    def add(self, user_id: str, category: str, text: str, *, thread_id: str | None = None, request_id: str | None = None,
            replaces: int | None = None) -> AddResult:
        """Store a fact. Single-valued categories (name, OS, language) supersede the active fact of that category;
        `replaces` names one of THIS user's active facts to supersede (a correction of a multi-valued fact).
        An identical active fact is not stored twice."""
        if category not in rules.CATEGORIES:
            raise UnsafeMemory("unknown_category")
        reason = rules.check_fact_text(text, self.max_chars)
        if reason:
            raise UnsafeMemory(reason)
        clean = rules.normalize(text)
        now = utc_now()
        with transaction(self.conn):
            active = [_row(r) for r in self.conn.execute(
                "SELECT * FROM user_memories WHERE user_id = ? AND status = 'active'", (user_id,))]
            for m in active:
                if m.category == category and rules.fold(m.text) == rules.fold(clean):
                    return AddResult(m, [], duplicate=True)
            to_supersede = [m for m in active if category in rules.SINGLE_VALUED and m.category == category]
            if replaces is not None:
                to_supersede += [m for m in active if m.memory_id == int(replaces) and m not in to_supersede]
            if len(active) - len(to_supersede) >= self.max_per_user:
                raise MemoryLimitReached(f"at most {self.max_per_user} active facts per user")
            cur = self.conn.execute(
                "INSERT INTO user_memories (user_id, category, text, status, source_thread_id, source_request_id, "
                "created_at, updated_at) VALUES (?,?,?,?,?,?,?,?)",
                (user_id, category, clean, "active", thread_id, request_id, now, now))
            new_id = int(cur.lastrowid)
            self._log(user_id, new_id, "add", None, clean, request_id, now)
            for old in to_supersede:
                self.conn.execute(
                    "UPDATE user_memories SET status = 'superseded', superseded_by = ?, updated_at = ? "
                    "WHERE user_id = ? AND memory_id = ?", (new_id, now, user_id, old.memory_id))
                self._log(user_id, old.memory_id, "supersede", old.text, clean, request_id, now)
        return AddResult(self.get(user_id, new_id), [m.memory_id for m in to_supersede])

    def forget(self, user_id: str, memory_ids: list[int], *, request_id: str | None = None) -> int:
        """Delete the user's own active facts and return how many. Deletion is real: the fact's text is erased from
        `user_memories`, from every `user_memory_history` row that mentions it, and so are the OLDER versions it
        replaced (forgetting 'I use macOS' also forgets the 'I use Windows' it superseded). Only a content-free
        'delete' row is left."""
        now = utc_now()
        deleted = 0
        with transaction(self.conn):
            for mid in memory_ids:
                cur = self.conn.execute(
                    "UPDATE user_memories SET status = 'deleted', text = '', updated_at = ? "
                    "WHERE user_id = ? AND memory_id = ? AND status = 'active'", (now, user_id, int(mid)))
                if not cur.rowcount:
                    continue
                deleted += 1
                chain = [int(mid)]
                frontier = [int(mid)]
                while frontier:                                   # older versions, however many corrections ago
                    marks = ",".join("?" * len(frontier))
                    frontier = [r["memory_id"] for r in self.conn.execute(
                        f"SELECT memory_id FROM user_memories WHERE user_id = ? AND superseded_by IN ({marks})",
                        (user_id, *frontier))]
                    chain += frontier
                for old in chain[1:]:
                    self.conn.execute("UPDATE user_memories SET status = 'deleted', text = '', updated_at = ? "
                                      "WHERE user_id = ? AND memory_id = ?", (now, user_id, old))
                for mem_id in chain:
                    self.conn.execute("UPDATE user_memory_history SET old_text = NULL, new_text = NULL "
                                      "WHERE user_id = ? AND memory_id = ?", (user_id, mem_id))
                self._log(user_id, int(mid), "delete", None, None, request_id, now)
        return deleted

    def _log(self, user_id, memory_id, action, old, new, request_id, now) -> None:
        self.conn.execute(
            "INSERT INTO user_memory_history (user_id, memory_id, action, old_text, new_text, request_id, changed_at) "
            "VALUES (?,?,?,?,?,?,?)", (user_id, memory_id, action, old, new, request_id, now))
