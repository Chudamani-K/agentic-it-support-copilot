"""Memory commands the user can type: list what is remembered, and forget some or all of it.

Deterministic on purpose: no LLM reads these messages, so neither a document nor a clever phrasing can make the assistant
delete or reveal memory, and the commands cost no quota. A command only matches when the WHOLE message is the command
(one short sentence); anything longer or mixed with a question goes through the normal pipeline instead.
Every operation is scoped to the authenticated `user_id` the caller passes in.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from copilot.memory import rules
from copilot.memory.store import Memory, MemoryStore

_PRE = r"^(?:(?:please|hey|ok|okay)[ ,]+)*"
_POST = r"(?:[ ,]+please)?$"

_LIST = [re.compile(_PRE + p + _POST, re.IGNORECASE) for p in (
    r"what (?:do|did|can|have) you (?:still )?(?:remember|know|store|stored|saved?|keep|kept)(?: so far)?(?: (?:about|on) me)?",
    r"what (?:do|did) you (?:have|got) (?:saved |stored )?(?:about|on) me",
    r"what (?:is|has been|have you) (?:been )?(?:saved|stored|remembered)(?: (?:about|on|for) me)?",
    r"what facts do you have (?:about|on) me",
    r"(?:show|list|display|tell) me (?:what you (?:remember|know|have saved|have stored)(?: about me)?|"
    r"everything you (?:remember|know)(?: about me)?)",
    r"(?:show|list|display) (?:me )?(?:all )?(?:my )?(?:saved )?(?:memories|memory|facts|profile)",
)]
_FORGET_ALL_BARE = re.compile(
    _PRE + r"forget (?:everything|all(?: of (?:it|that))?)(?: (?:that )?you (?:know|remember|have(?: saved| stored)?|saved|stored))?"
    r"(?: about me)?" + _POST, re.IGNORECASE)
_FORGET_ALL_NOUN = re.compile(
    _PRE + r"(?:forget|delete|erase|remove|clear|wipe) (?:everything|all(?: of)?(?: my| the)?|my|the) ?"
    r"(?:memories|memory|saved (?:facts|info|information|data)|facts|profile)(?: (?:that )?you (?:have|know|saved|stored|remember))?"
    r"(?: about me)?(?: from (?:your )?memory)?" + _POST, re.IGNORECASE)
_FORGET_ALL_YOU = re.compile(      # "erase everything you remember about me": framed by what the assistant knows, so no noun needed
    _PRE + r"(?:forget|delete|erase|remove|clear|wipe) (?:everything|all(?: of it)?) (?:that )?you (?:know|remember|have(?: saved| stored)?|saved|stored)"
    r"(?: about me)?" + _POST, re.IGNORECASE)
_FORGET_INDEX = re.compile(_PRE + r"forget (?:fact|memory|item|number|no\.?)\s*#?\s*(\d{1,3})" + _POST, re.IGNORECASE)
_FORGET_PHRASE = re.compile(
    _PRE + r"forget (?:that |about |the fact that |what i (?:said|told you) about )?(.{3,120}?)" + _POST, re.IGNORECASE)
_DELETE_FROM_MEMORY = re.compile(
    _PRE + r"(?:delete|remove|erase) (.{3,120}?) from (?:your |my )?(?:memory|memories|saved (?:facts|info|information)|profile)"
    + _POST, re.IGNORECASE)
# a "forget ..." that is really two requests, or a question, is not a memory command
_COMPOUND = re.compile(r"[?;\n]|,|[.!]\s+\S|\b(?:and|then|also|but)\s+(?:tell|give|show|send|answer|how|what|can|please|reset)\b",
                       re.IGNORECASE)


@dataclass(frozen=True)
class Command:
    kind: str                  # list | forget_all | forget_index | forget
    arg: str = ""              # the phrase to match (forget) or the 1-based position (forget_index)


@dataclass
class CommandResult:
    answer: str
    action: str                # audit label: list | forget | forget_all | forget_none
    changed: int = 0           # rows deleted
    matched: int = 0


def parse(text: str) -> Command | None:
    t = " ".join((text or "").split())
    if not t or len(t) > 160:
        return None
    core = t.rstrip(".!?")
    for p in _LIST:                                   # a listing request may be phrased as a question
        if p.match(core):
            return Command("list")
    if t.endswith("?") or _COMPOUND.search(core):     # a question, or two requests in one, is never a delete command
        return None
    if _FORGET_ALL_BARE.match(core) or _FORGET_ALL_NOUN.match(core) or _FORGET_ALL_YOU.match(core):
        return Command("forget_all")
    m = _FORGET_INDEX.match(core)
    if m:
        return Command("forget_index", m.group(1))
    m = _FORGET_PHRASE.match(core) or _DELETE_FROM_MEMORY.match(core)
    if m:
        return Command("forget", m.group(1).strip())
    return None


def numbered(store: MemoryStore, user_id: str) -> list[Memory]:
    """The user's active facts in the order the listing shows them (oldest first), so 'forget fact 2' is stable."""
    return sorted(store.active(user_id), key=lambda m: m.memory_id)


def execute(store: MemoryStore, user_id: str, cmd: Command, request_id: str | None = None) -> CommandResult:
    facts = numbered(store, user_id)
    if cmd.kind == "list":
        return CommandResult(_listing(facts), "list", 0, len(facts))
    if cmd.kind == "forget_all":
        n = store.forget(user_id, [m.memory_id for m in facts], request_id=request_id)
        text = (f"Done. I deleted all {n} saved fact{'s' if n != 1 else ''} about you." if n
                else "I didn't have anything saved about you, so there was nothing to delete.")
        return CommandResult(text, "forget_all" if n else "forget_none", n, len(facts))
    if cmd.kind == "forget_index":
        i = int(cmd.arg)
        targets = [facts[i - 1]] if 1 <= i <= len(facts) else []
    else:
        targets = _match(facts, cmd.arg)
    if not targets:
        return CommandResult("I couldn't find a saved fact matching that, so nothing was deleted. "
                             'Say "what do you remember about me" to see what I have saved.', "forget_none", 0, 0)
    deleted_texts = [m.text for m in targets]
    n = store.forget(user_id, [m.memory_id for m in targets], request_id=request_id)
    shown = "; ".join(f'"{t}"' for t in deleted_texts)
    return CommandResult(f"Done. I deleted {n} saved fact{'s' if n != 1 else ''}: {shown}. "
                         "I won't use it in future answers.", "forget", n, len(targets))


def _match(facts: list[Memory], phrase: str) -> list[Memory]:
    """Facts that best match the phrase: keyword overlap, plus a bonus for a category word ('my OS'). Ties are all deleted."""
    scored = []
    for m in facts:
        score = rules.overlap(phrase, m.text) * 2 + (1 if rules.category_hinted(phrase, m.category) else 0)
        if score > 0:
            scored.append((score, m))
    if not scored:
        return []
    top = max(s for s, _ in scored)
    return [m for s, m in scored if s == top]


def _listing(facts: list[Memory]) -> str:
    if not facts:
        return ("I don't have anything saved about you yet. When you mention things like your device or operating system "
                "while asking an IT question, I may remember them for next time. You can always ask me to forget them.")
    lines = "\n".join(f"{i}. ({m.category}) {m.text}" for i, m in enumerate(facts, start=1))
    return (f"Here is what I have saved about you (only you can see this):\n{lines}\n\n"
            'Say "forget fact 2", "forget that I use a MacBook" or "forget everything you know about me" to delete.')
