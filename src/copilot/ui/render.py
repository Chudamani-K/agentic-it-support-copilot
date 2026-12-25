"""Turning API data into safe markdown. Pure functions, no Streamlit imports, so they are unit-tested directly.

Everything that comes from a model, a document, a user or the web is UNTRUSTED. The pages render it only through these
helpers and never with Streamlit's raw-HTML switch:

* `safe_answer_markdown` keeps the formatting of a model answer (lists, bold, code) but removes what could leak data or
  mislead: images (a remote image is fetched automatically, a classic exfiltration channel), markdown links, autolinks and
  bare URLs (shown as plain code, not clickable), raw HTML (its `<` is escaped) and `$` (so it is not typeset as math).
* `md_escape` makes a short plain string (a document name, a memory fact) display literally.
* The only clickable links are web sources built from the structured citation: http/https URLs only, text escaped.
"""
import re
from typing import Any
from urllib.parse import urlsplit

MAX_ANSWER_CHARS = 20000
_CODE = re.compile(r"(```.*?```|`[^`\n]*`)", re.DOTALL)
_IMAGE = re.compile(r"!\[([^\]\n]*)\]\([^)\n]*\)")
_IMAGE_REF = re.compile(r"!\[([^\]\n]*)\]\[[^\]\n]*\]")
_LINK = re.compile(r"\[([^\]\n]+)\]\([^)\n]*\)")
_REF_DEF = re.compile(r"^[ ]{0,3}\[[^\]\n]+\]:[ \t]*\S+.*$", re.MULTILINE)
_AUTOLINK = re.compile(r"<((?:https?|ftp|mailto|javascript|data):[^>\s]*)>", re.IGNORECASE)
_BARE_URL = re.compile(r"\b(?:https?|ftp)://[^\s<>()\[\]`]+", re.IGNORECASE)
_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$&:^=])")


def md_escape(value: Any) -> str:
    """Display a plain string literally (no emphasis, links, headings, directives or math)."""
    return _SPECIAL.sub(r"\\\1", " ".join(str(value if value is not None else "").split()))


def _code_url(match: re.Match) -> str:
    url = match.group(0)
    core = url.rstrip(".,;:!?")
    return f"`{core}`{url[len(core):]}"


def _neutralize(segment: str) -> str:
    segment = _IMAGE.sub(lambda m: f"[image removed{': ' + m.group(1) if m.group(1) else ''}]", segment)
    segment = _IMAGE_REF.sub("[image removed]", segment)
    segment = _LINK.sub(lambda m: m.group(1), segment)                    # keep the words, drop the target
    segment = _REF_DEF.sub("", segment)
    segment = _AUTOLINK.sub(lambda m: f"`{m.group(1)}`", segment)
    segment = _BARE_URL.sub(_code_url, segment)
    segment = segment.replace("$", "\\$").replace("<", "&lt;")
    return segment


def safe_answer_markdown(text: Any) -> str:
    """The model's answer as markdown that cannot load, link to or typeset anything it should not."""
    raw = str(text if text is not None else "")[:MAX_ANSWER_CHARS]
    pieces = _CODE.split(raw)
    # even indexes are ordinary text, odd indexes are code spans/fences (kept as written: code is never interpreted)
    return "".join(piece if i % 2 else _neutralize(piece) for i, piece in enumerate(pieces))


def safe_url(url: Any) -> str | None:
    """The URL if it is a plain http(s) address a person may click, else None."""
    if not isinstance(url, str) or len(url) > 2000 or any(c.isspace() or ord(c) < 32 for c in url):
        return None
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password:
        return None
    return url.replace("(", "%28").replace(")", "%29").replace("<", "%3C").replace(">", "%3E")


OUTCOME_BADGES = {"answered": ":green-badge[Answered]", "abstained": ":orange-badge[Could not answer]",
                  "refused": ":red-badge[Refused]"}
ABSTAIN_LABELS = {
    "no_evidence": "nothing relevant was found in the documents you can access",
    "out_of_scope": "the question is not about IT support",
    "internal_only": "this depends on company-specific policy that is not in the documents",
    "validation_failed": "the draft answer failed the safety/grounding check",
    "external_unavailable": "web search was needed but is unavailable",
    "no_memory": "nothing relevant is saved about you",
    "credential_request": "passwords and other credentials are never shared",
}


def outcome_badge(outcome: str) -> str:
    return OUTCOME_BADGES.get(outcome, f":gray-badge[{md_escape(outcome)}]")


def abstain_label(reason: str | None) -> str | None:
    return ABSTAIN_LABELS.get(reason or "", None) if reason else None


def citation_markdown(c: dict) -> str:
    """One line per citation, built only from the structured fields (the id is the [C1] / [M1] / [W1] the answer cites)."""
    cid = md_escape(c.get("id", "?"))
    kind = c.get("source_type")
    if kind == "internal":
        where = [md_escape(c.get("document") or "document")]
        if c.get("section"):
            where.append(f"section *{md_escape(c['section'])}*")
        if c.get("page"):
            where.append(f"page {md_escape(c['page'])}")
        return f"**\\[{cid}\\]** " + ", ".join(where)
    if kind == "memory":
        return f"**\\[{cid}\\]** something you told me earlier ({md_escape(c.get('category') or 'saved fact')})"
    if kind == "external":
        title = md_escape(c.get("title") or c.get("domain") or "web page")
        url = safe_url(c.get("url"))
        domain = md_escape(c.get("domain") or (urlsplit(c["url"]).hostname if url else "") or "")
        link = f"[{title}]({url})" if url else f"{title} (link not shown: unsupported address)"
        return f"**\\[{cid}\\]** {link}" + (f" ({domain})" if domain else "") + " · web"
    return f"**\\[{cid}\\]** source"


def citations_markdown(citations: list[dict]) -> list[str]:
    return [citation_markdown(c) for c in citations if isinstance(c, dict)]


def _short(value: Any, limit: int = 80) -> str:
    if isinstance(value, bool) or value is None:
        return str(value).lower()
    if isinstance(value, (int, float)):
        return f"{value:g}" if isinstance(value, float) else str(value)
    if isinstance(value, (list, tuple)):
        return f"{len(value)} items"
    if isinstance(value, dict):
        return "{" + ", ".join(list(map(str, value))[:6]) + "}"
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def trace_rows(trace: list[dict]) -> list[dict]:
    """The decision trace as table rows (node, duration, key facts). Taken from the API's `trace` field only."""
    rows = []
    for event in trace or []:
        if not isinstance(event, dict):
            continue
        summary = event.get("summary") if isinstance(event.get("summary"), dict) else {}
        details = "; ".join(f"{k}={_short(v)}" for k, v in summary.items())
        rows.append({"step": str(event.get("node", "?")), "ms": round(float(event.get("duration_ms") or 0), 1),
                     "details": details[:300]})
    return rows


def evaluation_rows(modes: dict[str, dict]) -> list[dict]:
    rows = []
    for mode, data in modes.items():
        o, lat = data.get("overall", {}), data.get("latency_ms", {})
        rows.append({"mode": mode, "questions": data.get("n_ranked_questions"), "MRR": o.get("mrr"), "hit@1": o.get("hit@1"),
                     "recall@1": o.get("recall@1"), "recall@3": o.get("recall@3"), "recall@5": o.get("recall@5"),
                     "nDCG@5": o.get("ndcg@5"), "p50 ms": lat.get("p50") if isinstance(lat, dict) else lat})
    return rows
