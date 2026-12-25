"""Conversational and persistent memory (Phase 5).

rules.py         deterministic rules for what may be remembered (no LLM)
store.py         MemoryStore: per-user long-term facts in app.db (user_memories), every query scoped by user_id
commands.py      "what do you remember about me" / "forget ..." (no LLM)
extract.py       MemoryExtractor: the LLM proposes facts from the user's own message; rules and the store decide
conversation.py  ConversationStore: recent messages of a thread, LangGraph SqliteSaver checkpoints (data/checkpoints.db)
service.py       MemoryService: the single object the agent uses

Nothing in memory grants access. Roles and ACLs come only from the authenticated caller; remembered text reaches a prompt
only as delimited, untrusted context.
"""
from copilot.memory.conversation import ConversationStore, ThreadAccessError, thread_key, validate_thread_id
from copilot.memory.service import MemoryService
from copilot.memory.store import Memory, MemoryLimitReached, MemoryStore, UnsafeMemory

__all__ = ["ConversationStore", "Memory", "MemoryLimitReached", "MemoryService", "MemoryStore", "ThreadAccessError",
           "UnsafeMemory", "thread_key", "validate_thread_id"]
