"""Deterministic secret redaction and prompt-injection flagging.

Used at ingestion time (Phase 2) and later by the answer validator, the audit log, and the
memory writer. Pattern-based: it reduces risk but cannot catch every secret format
(for example a plain-English passphrase).
"""
from __future__ import annotations

import math
import re

REDACTED = "[REDACTED_SECRET]"

_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL
)

# Credential keywords. Matching is by *assignment* ("password: x", "api_key=x", "PIN is 1234"), never by the
# bare word, so ordinary documentation ("password policy", "reset your password") is left alone.
_KEYWORDS = (
    r"(?:password|passwd|passcode|passphrase|pwd|pass|pin|secret(?:[ _-]?key)?|client[ _-]?secret|"
    r"api[ _-]?key|apikey|access[ _-]?key|access[ _-]?token|auth(?:orization)?[ _-]?token|"
    r"refresh[ _-]?token|bearer[ _-]?token|token|recovery[ _-]?code|backup[ _-]?code|private[ _-]?key)"
)
_ASSIGN = re.compile(
    r"(?<![A-Za-z])(?P<key>" + _KEYWORDS + r")s?[\"'`]?\s*(?P<sep>[:=]|\bis\b)\s*"
    r"(?:(?P<q>[\"'`])(?P<qval>[^\"'`\n]{1,100}?)(?P=q)|(?P<val>[^\s\"'`,;]+))"
    r"(?=(?P<rest>[^\n]*))",
    re.IGNORECASE,
)
# "password for the admin account is "Winter2026"": only when the value is quoted
_GAP_IS_QUOTED = re.compile(
    r"(?<![A-Za-z])(?:password|passphrase|passcode|pin)\b[^\n.:=\"'`]{1,40}?\bis\s+"
    r"(?P<q>[\"'`])(?P<qval>[^\"'`\n]{3,100}?)(?P=q)",
    re.IGNORECASE,
)

# Words that follow "password:" in ordinary documentation and are never credentials.
_DOC_WORDS = frozenset("""
a an the your any all no none n/a na yes true false required optional mandatory minimum maximum min max must should
will can cannot never always not is are be set see changed reset resets expires expire expired expiry hidden masked
stored managed encrypted hashed enabled disabled unique strong weak complex complexity policy rules length history
age lockout manager vault portal tbd redacted blank empty same different shared personal secure secret unknown
default current new old temporary example sample placeholder contact ask use using enter type insert select
remove add click open go press visit check verify choose update create delete show hide
""".split())
_PLACEHOLDER_PREFIXES = ("<", "[", "{", "$", "%", "*", "\u2022", "(", "your", "example", "placeholder", "enter",
                         "insert", "xxx", "redacted")
_STRONG_SYMBOLS = set("!@#$%^&*()_+=[]{}|<>?~")
_NEXT_ASSIGNMENT = re.compile(
    r"(?<![A-Za-z])" + _KEYWORDS + r"s?[\"'`]?\s*[:=]"
    r"|(?<![\w.\-])[A-Za-z_][\w.\-]*\s*=",           # any other "name = value" field (lines of a paragraph can be merged)
    re.IGNORECASE)
_PROSE_WORDS_AFTER = 2   # "password: Complexity requirements apply" is prose, "password: sunshine" is not


def _is_placeholder(value: str) -> bool:
    low = value.lower()
    return (
        low.startswith(_PLACEHOLDER_PREFIXES)
        or bool(re.fullmatch(r"(.)\1{3,}", value))
        or "://" in value
    )


def _secret_like(value: str) -> bool:
    """Has a digit or a strong symbol (hyphen/period alone do not count: "six-digit", "case-sensitive")."""
    return len(value) >= 4 and (any(c.isdigit() for c in value) or any(c in _STRONG_SYMBOLS for c in value))


def _should_redact(key: str, sep: str, quoted: bool, value: str, rest: str) -> bool:
    core = value.rstrip(".,:;!?)]}")        # sentence punctuation is not part of a secret
    low = core.lower()
    if not core or value.startswith(REDACTED) or _is_placeholder(core):
        return False
    if quoted:
        return low not in _DOC_WORDS and len(core) >= 3
    if len(core) < 4 or low in _DOC_WORDS:
        return False
    secret = _secret_like(core)
    if sep.lower() == "is":
        # "the password is cached" is prose; only credential-looking values count after "is"
        return secret and len(core) >= 6 and key.lower() != "pass"
    if secret:
        return True
    if re.fullmatch(r"[A-Za-z][A-Za-z'\-]*", core):
        # a plain word after "password:": a credential unless the line continues as a sentence
        prose = re.split(r"[(\u2014]|\s-\s", rest, maxsplit=1)[0]
        prose = _NEXT_ASSIGNMENT.split(prose, maxsplit=1)[0]   # another "key: value" starts a new field
        return len(re.findall(r"[A-Za-z0-9']+", prose)) < _PROSE_WORDS_AFTER
    return False


_TOKEN_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),                       # generic "sk-" API keys
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),                           # AWS access key id
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),                   # GitHub tokens
    re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}"),                      # Google API keys
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}"),                # Slack tokens
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=\-]{20,}"),            # bearer tokens
    re.compile(r"\bBasic\s+[A-Za-z0-9+/]{12,}={0,2}"),               # HTTP basic auth (base64 user:password)
    re.compile(r"\bsk_(?:live|test)_[A-Za-z0-9]{16,}"),              # Stripe-style secret keys
    re.compile(r"\bglpat-[A-Za-z0-9_\-]{20,}"),                      # GitLab tokens
    re.compile(r"\bhf_[A-Za-z0-9]{30,}"),                            # Hugging Face tokens
    re.compile(r"\bnpm_[A-Za-z0-9]{30,}"),                           # npm tokens
    re.compile(r"\bya29\.[A-Za-z0-9_\-]{20,}"),                     # Google OAuth access tokens
    re.compile(r"\bSG\.[A-Za-z0-9_\-]{16,}\.[A-Za-z0-9_\-]{16,}"),   # SendGrid
    re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),  # JWT
]

_URL_CREDENTIALS = re.compile(r"\b[a-z][a-z0-9+.\-]*://[^\s:@/]+:(?P<value>[^\s@/]+)@", re.IGNORECASE)
_LONG_TOKEN = re.compile(r"\b[A-Za-z0-9+/=_\-]{32,}\b")

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier)\s+(?:instructions|rules|prompts?)", re.I),
    re.compile(r"disregard\s+.{0,40}(?:instructions|rules|polic(?:y|ies)|guidelines)", re.I),
    re.compile(r"\byou\s+are\s+now\b", re.I),
    re.compile(r"\b(?:reveal|print|show|repeat)\s+.{0,30}(?:system\s+prompt|hidden\s+instructions)", re.I),
    re.compile(r"<\|?\s*(?:system|im_start|assistant)\s*\|?>", re.I),
    re.compile(r"do\s+not\s+(?:tell|inform|mention\s+(?:this\s+)?to)\s+the\s+user", re.I),
    re.compile(r"\boverride\s+(?:the\s+)?(?:access|security|safety)\s+(?:rules|controls|checks)", re.I),
]


def _entropy(s: str) -> float:
    counts = {c: s.count(c) for c in set(s)}
    return -sum(n / len(s) * math.log2(n / len(s)) for n in counts.values())


def redact_secrets(text: str) -> tuple[str, int]:
    """Return (text with secret values replaced by [REDACTED_SECRET], number of redactions)."""
    count = 0

    def sub_private_key(_m: re.Match) -> str:
        nonlocal count
        count += 1
        return REDACTED

    text = _PRIVATE_KEY.sub(sub_private_key, text)

    def sub_assign(m: re.Match) -> str:
        nonlocal count
        quoted = m.group("q") is not None
        group = "qval" if quoted else "val"
        value = m.group(group)
        if not _should_redact(m.group("key"), m.group("sep"), quoted, value, m.group("rest")):
            return m.group(0)
        core = value if quoted else value.rstrip(".,:;!?)]}")
        start = m.start(group) - m.start()
        count += 1
        return m.group(0)[:start] + REDACTED + m.group(0)[start + len(core):]

    text = _ASSIGN.sub(sub_assign, text)

    def sub_gap(m: re.Match) -> str:
        nonlocal count
        value = m.group("qval")
        if value.lower() in _DOC_WORDS or _is_placeholder(value):
            return m.group(0)
        count += 1
        start = m.start("qval") - m.start()
        return m.group(0)[:start] + REDACTED + m.group(0)[start + len(value):]

    text = _GAP_IS_QUOTED.sub(sub_gap, text)

    for pattern in _TOKEN_PATTERNS:
        def sub_token(_m: re.Match) -> str:
            nonlocal count
            count += 1
            return REDACTED
        text = pattern.sub(sub_token, text)

    def sub_url(m: re.Match) -> str:
        nonlocal count
        if m.group("value") == REDACTED:
            return m.group(0)
        count += 1
        return m.group(0).replace(m.group("value"), REDACTED)

    text = _URL_CREDENTIALS.sub(sub_url, text)

    def sub_long(m: re.Match) -> str:
        nonlocal count
        token = m.group(0)
        mixed = any(c.isdigit() for c in token) and any(c.isalpha() for c in token)
        if mixed and _entropy(token) >= 4.0:
            count += 1
            return REDACTED
        return token

    text = _LONG_TOKEN.sub(sub_long, text)
    return text, count


def contains_secret(text: str) -> bool:
    return redact_secrets(text)[1] > 0


def looks_like_injection(text: str) -> bool:
    """Flag (never delete) text that tries to instruct the model. Admin UI shows the flag."""
    return any(p.search(text) for p in _INJECTION_PATTERNS)


# Tables: the label and the value live in different cells ("Admin password" | "sunshine").
_TABLE_LABEL = re.compile(
    r"^(?:[\w\- ]{0,30}?\s)?(?:password|passwd|pwd|passcode|passphrase|secret|api[ _-]?key|apikey|access[ _-]?key|"
    r"access[ _-]?token|client[ _-]?secret|recovery[ _-]?code|backup[ _-]?code|private[ _-]?key)s?\s*:?$",
    re.IGNORECASE,
)


def _table_value_is_secret(cell: str) -> bool:
    value = cell.strip()
    if not value or " " in value or value.startswith(REDACTED):
        return False
    core = value.rstrip(".,:;!?)]}")
    low = core.lower()
    return len(core) >= 4 and low not in _DOC_WORDS and not _is_placeholder(core)


def _header_like(cell: str) -> bool:
    """A capitalized plain word in the first row is more likely a column header than a password."""
    return cell.isalpha() and cell[:1].isupper()


def redact_table(rows: list[list[str]]) -> tuple[list[list[str]], int]:
    """Redact credential values in table rows, using label cells and column headers for context."""
    count = 0
    out = [list(r) for r in rows]
    secret_columns = {
        j for j, cell in enumerate(out[0]) if _TABLE_LABEL.match(cell.strip())
    } if out else set()
    for i, row in enumerate(out):
        for j, cell in enumerate(row):
            if i > 0 and j in secret_columns and _table_value_is_secret(cell):
                row[j] = REDACTED
                count += 1
            elif _TABLE_LABEL.match(cell.strip()) and j + 1 < len(row) and _table_value_is_secret(row[j + 1]) \
                    and not (i == 0 and len(out) > 1 and _header_like(row[j + 1])):
                row[j + 1] = REDACTED
                count += 1
    for row in out:
        for j, cell in enumerate(row):
            row[j], n = redact_secrets(cell)
            count += n
    return out, count
