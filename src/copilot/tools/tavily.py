"""External web search: query sanitizer, domain policy and the Tavily client.

The agent never sends a user's question to the web as typed. `sanitize_external_query()` removes internal
identifiers first (and refuses to send anything that still looks like a secret); the gate that decides *whether*
to search at all lives in copilot.agents.gates (a unit-tested function, not a prompt).
Search results are untrusted text: they are normalized here and wrapped as data when shown to the LLM.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlparse

from copilot.config import Settings
from copilot.secrets import redact_secrets

# Official vendor documentation and status pages are searched first (and marked as official for the grader).
OFFICIAL_DOMAINS: tuple[str, ...] = (
    "learn.microsoft.com", "support.microsoft.com", "microsoft.com", "status.cloud.microsoft",
    "azure.status.microsoft", "support.google.com", "workspace.google.com", "cloud.google.com",
    "support.apple.com", "apple.com", "zoom.us", "support.zoom.us", "slack.com", "atlassian.com",
    "docs.github.com", "githubstatus.com", "cisco.com", "fortinet.com", "paloaltonetworks.com",
)

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_TICKET = re.compile(r"\b(?:INC|REQ|CHG|TKT|TICKET|RITM)[-# ]?\d{4,}\b", re.IGNORECASE)
_EMPLOYEE_ID = re.compile(r"\b(?:EMP|EMPID|STAFF)[-# ]?\d{4,}\b", re.IGNORECASE)
_URL = re.compile(r"\bhttps?://\S+", re.IGNORECASE)
_SPACES = re.compile(r"\s+")


@dataclass
class SanitizedQuery:
    query: str
    blocked: bool = False
    reason: str = ""
    removed: list[str] = field(default_factory=list)


def sanitize_external_query(text: str, company_domains: tuple[str, ...] = ()) -> SanitizedQuery:
    """Return the text that may leave the company network, or blocked=True if nothing safe remains."""
    if not text or not text.strip():
        return SanitizedQuery("", True, "empty query")
    _, secrets = redact_secrets(text)
    if secrets:
        return SanitizedQuery("", True, "the query contains something that looks like a credential")
    removed: list[str] = []
    out = text
    for name, pattern in (("email", _EMAIL), ("url", _URL), ("ip_address", _IPV4), ("ticket_id", _TICKET),
                          ("employee_id", _EMPLOYEE_ID)):
        out, n = pattern.subn(" ", out)
        if n:
            removed.append(name)
    for domain in company_domains:
        out, n = re.subn(r"(?:[\w-]+\.)*" + re.escape(domain), " ", out, flags=re.IGNORECASE)
        if n:
            removed.append("company_hostname")
    out = _SPACES.sub(" ", out).strip(" ,;:-")
    if len(re.findall(r"[A-Za-z0-9]+", out)) < 2:
        return SanitizedQuery("", True, "nothing left to search for after removing internal identifiers", removed)
    return SanitizedQuery(out[:300], False, "", sorted(set(removed)))


@dataclass
class WebResult:
    url: str
    title: str
    snippet: str
    domain: str
    published: str | None = None
    official: bool = False


def domain_of(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def is_official(domain: str) -> bool:
    return any(domain == d or domain.endswith("." + d) for d in OFFICIAL_DOMAINS)


class SearchError(Exception):
    """Search is unavailable (no key, network error, quota). The agent continues without external evidence."""


class SearchLike(Protocol):
    def search(self, query: str) -> list[WebResult]: ...


class TavilySearch:
    """Searches official vendor domains first; falls back to an unrestricted search when they return nothing."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self._client = client

    def _get_client(self):
        if self._client is None:
            key = self.settings.tavily_api_key
            if key is None or not key.get_secret_value().strip():
                raise SearchError("TAVILY_API_KEY is not set (add it to your local .env file)")
            from tavily import TavilyClient

            self._client = TavilyClient(api_key=key.get_secret_value())
        return self._client

    def search(self, query: str) -> list[WebResult]:
        client = self._get_client()
        n = self.settings.tavily_max_results
        results = self._query(client, query, n, list(OFFICIAL_DOMAINS))
        if not results:
            results = self._query(client, query, n, None)
        return results

    @staticmethod
    def _query(client, query: str, n: int, include_domains: list[str] | None) -> list[WebResult]:
        kwargs: dict[str, Any] = {"query": query, "max_results": n, "search_depth": "basic"}
        if include_domains:
            kwargs["include_domains"] = include_domains
        try:
            raw = client.search(**kwargs)
        except Exception as exc:
            raise SearchError(f"web search failed ({type(exc).__name__})") from None
        out: list[WebResult] = []
        for item in (raw or {}).get("results", []):
            url = str(item.get("url") or "")
            if not url.startswith(("http://", "https://")):
                continue
            domain = domain_of(url)
            out.append(WebResult(url=url, title=str(item.get("title") or "")[:200],
                                 snippet=str(item.get("content") or "")[:800], domain=domain,
                                 published=item.get("published_date"), official=is_official(domain)))
        return out
