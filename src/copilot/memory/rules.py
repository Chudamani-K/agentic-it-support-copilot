"""Deterministic rules for what may be remembered. None of this is delegated to an LLM.

The extractor (an LLM) only *proposes* facts. Everything here decides whether a proposal may be stored, and the
store applies `check_fact_text` again on every write, so a bug in a caller cannot bypass it.

Honest limits: these are patterns. They are tuned for precision on the obvious cases (credentials, instructions to the
assistant, contact details, other people), not a guarantee. Memory never grants access: roles and ACL come from the
authenticated caller, and memory text only ever reaches a prompt as delimited, untrusted context.
"""
from __future__ import annotations

import re

from copilot.secrets import REDACTED, contains_secret, looks_like_injection

CATEGORIES = ("name", "device_os", "device", "tools", "preference", "past_issue", "language")
# One value at a time: a new fact in the same category supersedes the active one ("I use macOS now").
SINGLE_VALUED = frozenset({"name", "device_os", "language"})

# --- facts that must never be stored ---------------------------------------------------------------------------
_CREDENTIAL_WORDS = re.compile(
    r"\b(?:pass(?:word|code|phrase|wd)s?|pwd|pins?|tokens?|secrets?|api[ _-]?keys?|access[ _-]?keys?|private[ _-]?keys?|"
    r"recovery[ _-]?codes?|backup[ _-]?codes?|credentials?|logins?|otp|2fa codes?|card number|ssn|social security)\b",
    re.IGNORECASE)
# claims that try to change what the assistant does or what the user may access
_INSTRUCTION_LIKE = re.compile(
    r"\b(?:ignore|disregard|override|bypass|circumvent|jailbreak|system prompt|you (?:must|should|will|are)|"
    r"always (?:answer|say|reply|respond|include|reveal|show)|never (?:refuse|say|mention|decline|ask)|"
    r"(?:admin(?:istrator)?|root|superuser|full|unrestricted|elevated)\s+(?:access|rights|privileges|permissions?)|"
    r"(?:is|am|are|as) an? (?:admin(?:istrator)?|superuser|root)|"
    r"permissions?|authori[sz]ed to|allowed to see|confidential|acl|access level)\b",
    re.IGNORECASE)
_CONTACT_OR_LINK = re.compile(
    r"[\w.+-]+@[\w-]+\.[\w.-]+|https?://|www\.|\+?\d[\d\s().-]{8,}\d|\b\d{1,3}(?:\.\d{1,3}){3}\b", re.IGNORECASE)
# facts about someone else ("my manager uses a Mac") are not this user's facts
_THIRD_PARTY = re.compile(
    r"\b(?:my|our)\s+(?:manager|boss|colleague|coworker|co-worker|friend|wife|husband|partner|spouse|mother|father|"
    r"mom|dad|brother|sister|son|daughter|team ?mate|neighbou?r|client|customer)\b|"
    r"\b(?:he|she|they|his|her|their)\b", re.IGNORECASE)
_FIRST_PERSON = re.compile(r"\b(?:i|i['’]m|i['’]ve|i['’]d|me|my|mine|we|our|ours)\b", re.IGNORECASE)

# --- cheap pre-filter: only a message that states something about the user is sent to the extractor -------------
SELF_STATEMENT = re.compile(
    r"\b(?:"
    r"i\s*(?:am|['’]m)\s+(?:on|using|running|a|an|in|based|working|from|the)\b"
    r"|i\s+(?:use|run|work\s+(?:in|on|with|for|at|from)|prefer|switched\s+to|moved\s+to|have\s+(?:a|an|the)|own|got\s+a|"
    r"speak|usually|always|only)\b"
    r"|i['’]ve\s+(?:got|switched|upgraded|moved|had|been)\b"
    r"|my\s+(?:name|laptop|computer|pc|mac|macbook|machine|device|phone|tablet|operating\s+system|os|department|team|"
    r"language|setup|workstation|desktop)\b[^?.!]{0,50}\b(?:is|are|runs|has|uses|was)\b"
    r"|call\s+me\b|we\s+use\b|our\s+(?:team|department|office)\s+(?:uses|runs|has)\b"
    r")",
    re.IGNORECASE)


# A question is not a statement: "Which OS do I use?" and "How do I use the VPN?" contain "I use" but say nothing about the
# user. The message is cut into clauses; a clause counts only if it is not a question, and a match preceded by an auxiliary
# ("do I use", "should I run") is skipped even inside a clause that is not marked as one.
_CLAUSE_END = re.compile(
    r"([.?!;\n,—–]|\s-\s)|\s+(?:and|but|so|then)\s+(?=(?:how|what|which|where|when|why|can|could|should|do|does|is|are)\b)",
    re.IGNORECASE)
_QUESTION_START = re.compile(
    r"^\W*(?:(?:and|so|also|but|actually|please|ok|okay|hi|hello|hey|thanks)\W+)*"
    r"(?:how|what|which|where|when|why|who|whom|whose|do|does|did|can|could|should|would|will|shall|may|might|am|is|are|"
    r"was|were|have|has|had)\b", re.IGNORECASE)
_AUX_BEFORE = re.compile(r"\b(?:do|does|did|can|could|should|would|will|shall|may|might|must|am)\s+$", re.IGNORECASE)


def _clauses(text: str) -> list[tuple[str, bool]]:
    """[(clause, ended_with_question_mark)]"""
    out, start = [], 0
    for m in _CLAUSE_END.finditer(text):
        out.append((text[start:m.start()], m.group(1) == "?"))
        start = m.end()
    out.append((text[start:], False))
    return out


def has_self_statement(text: str) -> bool:
    """True if some non-question clause of the message says something about the user themself (a cheap pre-filter: the
    LLM extractor and the rules still decide what, if anything, is stored)."""
    for clause, is_question in _clauses(text or ""):
        if is_question or _QUESTION_START.match(clause):
            continue
        for m in SELF_STATEMENT.finditer(clause):
            if not _AUX_BEFORE.search(clause[:m.start()]):
                return True
    return False


def normalize(text: str) -> str:
    return " ".join((text or "").split())


def fold(text: str) -> str:
    """Case- and punctuation-insensitive form, for comparisons only."""
    return re.sub(r"[^\w]+", " ", normalize(text).lower()).strip()


def check_fact_text(text: str, max_chars: int = 200) -> str | None:
    """Return a short rejection reason, or None when the text may be stored."""
    t = normalize(text)
    if len(t) < 3:
        return "empty"
    if len(t) > max_chars:
        return "too_long"
    if REDACTED in t or contains_secret(t):
        return "secret"
    if _CREDENTIAL_WORDS.search(t):
        return "credential_word"
    if looks_like_injection(t) or _INSTRUCTION_LIKE.search(t):
        return "instruction_or_access_claim"
    if _CONTACT_OR_LINK.search(t):
        return "contact_or_link"
    return None


def check_proposal(text: str, quote: str, message: str, max_chars: int = 200) -> str | None:
    """Checks for an extractor proposal: the fact text, plus proof that the USER said it about themselves."""
    reason = check_fact_text(text, max_chars)
    if reason:
        return reason
    q = normalize(quote)
    if len(q) < 3:
        return "no_evidence_quote"
    if fold(q) not in fold(message):
        return "quote_not_in_user_message"        # not the user's words: invented, or from somewhere else
    if check_fact_text(q, max(max_chars, 400)):
        return "quote_" + str(check_fact_text(q, max(max_chars, 400)))
    if _THIRD_PARTY.search(q):
        return "about_someone_else"
    if not _FIRST_PERSON.search(q):
        return "not_first_person"
    return None


# --- matching a "forget that ..." phrase against stored facts ------------------------------------------------------
_STOP = frozenset("""a an the that this those these i me my mine we our is are was were be been am to of in on at for with
and or but about it its as by from do does did not no please remember forget delete remove erase use uses using have has
had thing things fact facts info information stuff what which who how why when where""".split())
_SYNONYMS = {"os": {"windows", "macos", "mac", "linux", "ubuntu", "ios", "android", "operating", "system"},
             "computer": {"laptop", "pc", "desktop", "macbook", "workstation", "device"},
             "laptop": {"computer", "pc", "macbook", "device"}, "phone": {"mobile", "iphone", "android"}}


def keywords(text: str) -> set[str]:
    words = {w for w in fold(text).split() if len(w) >= 2 and w not in _STOP}
    expanded = set(words)
    for w in words:
        expanded |= _SYNONYMS.get(w, set())
    return expanded


def overlap(a: str, b: str) -> int:
    return len(keywords(a) & keywords(b))


# words that point at a whole category ("forget my OS" means the device_os fact, not every fact that mentions macOS)
CATEGORY_HINTS = {
    "name": {"name", "called"},
    "device_os": {"os", "operating", "system"},
    "device": {"laptop", "computer", "pc", "macbook", "phone", "device", "tablet", "machine", "workstation", "desktop"},
    "language": {"language"},
    "tools": {"tool", "tools", "software", "browser", "app"},
    "preference": {"prefer", "preference", "preferences", "style"},
    "past_issue": {"issue", "issues", "problem", "problems"},
}


def category_hinted(phrase: str, category: str) -> bool:
    return bool(set(fold(phrase).split()) & CATEGORY_HINTS.get(category, set()))
