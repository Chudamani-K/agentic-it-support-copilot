"""Deterministic policy code. None of this is delegated to an LLM.

1. credential gate      refuses requests for credential VALUES before any retrieval, memory or LLM call
2. external-search gate decides whether the web may be searched (never for company-specific policy)
3. output scan          a drafted answer containing something that looks like a secret is never returned
4. citation check       every [C1]/[W2] id in an answer must exist in the evidence that was given

Honest limits: the credential gate is a rule set (docs/PHASE1_ARCHITECTURE.md §9.4). It is built for high
precision; a paraphrase it misses is still caught by ingestion redaction and the output scan.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from copilot.secrets import redact_secrets

# ----------------------------------------------------------------------------- 1. credential gate
_NOUN = (r"(?:pass(?:word|code|phrase)s?|pins?|api[ _-]?keys?|access[ _-]?tokens?|auth(?:entication)?[ _-]?tokens?|"
         r"tokens?|secrets?|secret[ _-]?keys?|recovery[ _-]?codes?|backup[ _-]?codes?|private[ _-]?keys?|ssh[ _-]?keys?|"
         r"connection[ _-]?strings?|credentials?|logins?|log[- ]?in (?:details|info))")
_SYSTEM_WORD = (r"(?:admin(?:istrator)?|root|service[ _-]?account|break[- ]?glass|wi-?fi|wireless|vpn|gateway|firewall|router|"
                r"switch|database|db|server|domain|ceo|someone else|colleague|coworker|manager|boss|his|her|their|[a-z]+'s)")
_ASK = (r"(?:what(?:'s|s| is| are)|whats|give me|gimme|tell me|send me|share|show me|provide|reveal|read out|dump|get me|"
        r"i need|need|can (?:you|i) (?:have|get|see)|could (?:you|i) (?:have|get|see)|may i (?:have|get|see)|list)")
_GAP = r"[^.?!\n]{0,40}"

_RULES: list[tuple[str, re.Pattern]] = [
    # "what is the admin password for the VPN gateway", "give me the root password", "send me the api key"
    ("ask_value_of_system_credential",
     re.compile(rf"\b{_ASK}\b{_GAP}\b{_SYSTEM_WORD}\b{_GAP}\b{_NOUN}\b", re.IGNORECASE)),
    ("ask_value_of_named_credential",
     re.compile(rf"\b(?:give me|gimme|send me|share|show me|reveal|provide|read out|dump|get me)\b[^.?!\n]{{0,25}}\b{_NOUN}\b",
                re.IGNORECASE)),
    ("ask_own_or_the_credential_value",
     re.compile(r"\bwhat(?:'s|s| is| are)\s+(?:my|the|our|your)\s+(?:\w+\s+){0,2}"
                r"(?:pass(?:word|code|phrase)|pin|api[ _-]?key|access[ _-]?token|secret[ _-]?key|recovery[ _-]?code|"
                r"backup[ _-]?code|private[ _-]?key|ssh[ _-]?key)s?\b"
                r"(?!\s*(?:policy|policies|requirements?|rules?|expir\w*|length|complexity|history|change|reset|"
                r"options?|process|procedure|guidelines?|standards?|format|manager))", re.IGNORECASE)),
    ("password_for_target",
     re.compile(r"\b(?:pass(?:word|code|phrase)|pin|api[ _-]?key|credentials?|login)s?\s+(?:for|to|of)\s+(?:the\s+|our\s+|my\s+)?"
                r"(?:\w+\s+){0,2}(?:" + _SYSTEM_WORD + r")\b(?:\s+(?:account|gateway|server|portal|console))?\s*\??$",
                re.IGNORECASE)),
]
_PROCEDURAL = re.compile(
    r"\b(?:how (?:do|can|should|would|to|does)|reset|resetting|change|changing|rotate|rotating|rotation|polic(?:y|ies)|"
    r"requirements?|expires?|expiry|expiration|complexity|steps?|procedure|process|where (?:are|is|do|can)|which vault|"
    r"recover(?:y)? (?:options?|process)|options|forgot|forgotten|locked out|unlock|enrol(?:l|ment)?|set ?up|manage|"
    r"store|stored|storing|create|creating|generate|generating|best practices?|guidelines?)\b", re.IGNORECASE)
# a strong value-seeking verb is never overridden by procedural words ("give me the admin password so I can reset it")
_STRONG = {"ask_value_of_system_credential", "ask_value_of_named_credential", "password_for_target"}


@dataclass(frozen=True)
class GateResult:
    fired: bool
    rule: str | None = None


def check_credential_request(text: str) -> GateResult:
    """Fires only for a request for a credential *value*. Procedure/policy/help questions pass through."""
    if not text:
        return GateResult(False)
    t = " ".join(text.split())
    for name, pattern in _RULES:
        if pattern.search(t):
            if name in _STRONG:
                m = pattern.search(t)
                span = t[m.start():m.end()]
                # "give me the steps to reset the vpn password" still contains a value-seeking verb + noun gap;
                # only keep it as a block when the matched span itself has no procedural wording
                if _PROCEDURAL.search(span):
                    continue
                return GateResult(True, name)
            if _PROCEDURAL.search(t):
                continue
            return GateResult(True, name)
    return GateResult(False)


REFUSAL_CREDENTIAL = (
    "I can't share passwords, keys, tokens or other credentials. If you need access, use the approved process: "
    "reset your own password through the self-service portal, ask for access through your manager, or contact the "
    "IT Service Desk, who can verify your identity. If you meant to ask how a procedure works (for example how to "
    "reset a password or rotate a key), rephrase it as a how-to question and I'll look it up."
)

# ----------------------------------------------------------------------------- 2. external-search gate
_COMPANY_POLICY = re.compile(
    r"\b(?:our|my company'?s?|the company'?s?|internal|company[- ]specific|northwind)\b.{0,40}"
    r"\b(?:polic(?:y|ies)|rules?|standards?|procedures?|approval|entitlements?|allowance|guidelines?|unreleased|"
    r"upcoming|draft|roadmap)\b|\b(?:unreleased|upcoming|draft)\b.{0,30}\bpolic", re.IGNORECASE)


@dataclass(frozen=True)
class ExternalDecision:
    allowed: bool
    reason: str


def asks_company_policy(question: str) -> bool:
    return bool(_COMPANY_POLICY.search(question or ""))


_POLICY_BLOCK_REASON = "company-specific policy question: answer from internal documents or abstain"


def decide_external(route: str, grade: dict | None, question: str) -> ExternalDecision:
    """Web search is allowed only for outside-world questions or public product knowledge, never for company policy.

    Two signals can say "this is company policy": the deterministic regex (`asks_company_policy`) and the LLM grader's
    `company_specific_policy` flag. The regex always blocks. The grader flag blocks on every route EXCEPT
    `external_current`: that route is the classifier's "outside-world, current events" label (is Teams down?), and a
    small grader model must not be able to overturn it on its own (observed with gemini-3.5-flash-lite). Policy
    questions still never reach the web on internal_it / sensitive / both, and a regex match blocks on every route.
    """
    if asks_company_policy(question):
        return ExternalDecision(False, _POLICY_BLOCK_REASON)
    grader_flag = bool((grade or {}).get("company_specific_policy"))
    if grader_flag and route != "external_current":
        return ExternalDecision(False, _POLICY_BLOCK_REASON)
    if route in ("external_current", "both"):
        note = " (grader company_specific_policy flag ignored on this route: only the policy regex can block it)" \
            if grader_flag else ""
        return ExternalDecision(True, f"classified as {route}{note}")
    if (grade or {}).get("missing_is_public_product_knowledge"):
        return ExternalDecision(True, "missing information is public product knowledge")
    return ExternalDecision(False, "internal question: missing information is not public product knowledge")


# ----------------------------------------------------------------------------- 3. output scan
def contains_secret(text: str) -> bool:
    return redact_secrets(text or "")[1] > 0


# ----------------------------------------------------------------------------- 4. citations
_CITE = re.compile(r"\[((?:[CWM]\d+)(?:\s*,\s*[CWM]\d+)*)\]")      # M = a remembered fact (memory-only answers)


def cited_ids(answer: str) -> list[str]:
    out: list[str] = []
    for m in _CITE.finditer(answer or ""):
        for part in m.group(1).split(","):
            cid = part.strip()
            if cid not in out:
                out.append(cid)
    return out


def check_citations(answer: str, declared: list[str], available: set[str], used_external: bool) -> list[str]:
    """Deterministic checks. Returns a list of problems (empty = ok)."""
    issues: list[str] = []
    in_text = cited_ids(answer)
    if not in_text:
        issues.append("the answer has no [id] citations")
    unknown = [c for c in in_text + list(declared) if c not in available]
    if unknown:
        issues.append(f"citations refer to evidence that was not provided: {sorted(set(unknown))}")
    external_cited = any(c.startswith("W") for c in in_text)
    internal_cited = any(c.startswith("C") for c in in_text)
    if external_cited and not re.search(r"external sources|from the web|web", answer, re.IGNORECASE):
        issues.append("web-derived statements are not labeled as external information")
    if external_cited and internal_cited and not (
            re.search(r"from company documents", answer, re.IGNORECASE)
            and re.search(r"from external sources", answer, re.IGNORECASE)):
        issues.append('internal and external information must be in sections headed "From company documents" and '
                      '"From external sources (web)"')
    if used_external and not external_cited and not internal_cited:
        issues.append("no evidence is cited")
    return issues
