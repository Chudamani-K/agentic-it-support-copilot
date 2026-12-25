"""Turns an answered conversation turn into stored facts. The LLM proposes; deterministic code decides.

What the extractor sees: ONLY the user's own message (never documents, web results or assistant replies) and the
user's current facts (to detect corrections). What gets stored: a proposal that passes `rules.check_proposal` (the text is
safe, and the quote really appears in the user's message, in the first person, about the user) and then `MemoryStore.add`,
which applies the text rules again. A message that contains a secret is not sent to the model at all.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from copilot.agents.schemas import MemoryExtractOut
from copilot.llm.gemini import LLMError, LLMLike
from copilot.memory import rules
from copilot.memory.store import MemoryLimitReached, MemoryStore, UnsafeMemory
from copilot.prompts import memory_extract as p_extract
from copilot.secrets import contains_secret, redact_secrets

MAX_FACTS_PER_TURN = 5
MAX_KNOWN_IN_PROMPT = 30


@dataclass
class ExtractionOutcome:
    action: str                                   # audit label, e.g. extract:add=1,supersede=1 | extract_skipped:why
    added: int = 0
    superseded: int = 0
    skipped: str | None = None                    # why no proposal was even requested (or the LLM failed)
    rejected: list[str] = field(default_factory=list)      # reasons proposals were refused (no fact text)
    categories: list[str] = field(default_factory=list)
    usage: list[dict] = field(default_factory=list)
    model: str | None = None

    @property
    def written(self) -> int:
        return self.added + self.superseded


class MemoryExtractor:
    def __init__(self, store: MemoryStore, llm: LLMLike, max_chars: int = 200) -> None:
        self.store, self.llm, self.max_chars = store, llm, max_chars

    def run(self, user_id: str, message: str, *, request_id: str | None = None,
            thread_id: str | None = None) -> ExtractionOutcome:
        if not rules.has_self_statement(message):
            return self._skip("no_self_statement")
        if contains_secret(message):
            return self._skip("secret_in_message")      # nothing derived from a message that carries a secret is kept
        known = self.store.active(user_id)
        known_view = [{"id": m.memory_id, "category": m.category, "text": m.text}
                      for m in known[:MAX_KNOWN_IN_PROMPT]]
        safe_message = redact_secrets(message)[0][:2000]
        try:
            res = self.llm.generate_structured(task="memory_extract", system=p_extract.SYSTEM,
                                               user=p_extract.build_user(safe_message, known_view),
                                               schema=MemoryExtractOut)
        except LLMError as exc:                         # quota, outage, bad output: the answer was already produced
            return self._skip(f"llm_error:{exc.code}", action=f"extract_error:{exc.code}")
        out = ExtractionOutcome(action="extract:none", model=res.model,
                                usage=[{"task": "memory_extract", "model": res.model,
                                        "input_tokens": res.usage.input_tokens, "output_tokens": res.usage.output_tokens}])
        known_ids = {m.memory_id for m in known}
        for fact in res.parsed.facts[:MAX_FACTS_PER_TURN]:
            reason = rules.check_proposal(fact.text, fact.quote, message, self.max_chars)
            if reason:
                out.rejected.append(reason)
                continue
            replaces = fact.replaces_id if fact.replaces_id in known_ids else None    # only THIS user's active facts
            try:
                added = self.store.add(user_id, fact.category, fact.text, thread_id=thread_id,
                                       request_id=request_id, replaces=replaces)
            except UnsafeMemory as exc:
                out.rejected.append(exc.reason)
                continue
            except MemoryLimitReached:
                out.rejected.append("limit_reached")
                continue
            if added.duplicate:
                out.rejected.append("duplicate")
                continue
            out.added += 1
            out.superseded += len(added.superseded)
            out.categories.append(fact.category)
        if out.written or out.rejected:
            out.action = f"extract:add={out.added},supersede={out.superseded}" + (
                f",rejected={len(out.rejected)}" if out.rejected else "")
        return out

    @staticmethod
    def _skip(reason: str, action: str | None = None) -> ExtractionOutcome:
        return ExtractionOutcome(action=action or f"extract_skipped:{reason}", skipped=reason)
