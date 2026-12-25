import pytest

from copilot.config import Settings
from copilot.tools.tavily import OFFICIAL_DOMAINS, SearchError, TavilySearch, domain_of, is_official


class FakeTavily:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def search(self, **kw):
        self.calls.append(kw)
        r = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(r, Exception):
            raise r
        return r


def hit(url="https://learn.microsoft.com/a", title="T", content="c", **kw):
    return {"url": url, "title": title, "content": content, **kw}


def search(fake, **settings):
    return TavilySearch(Settings(_env_file=None, **settings), client=fake)


def test_official_domains_are_searched_first_and_results_are_normalized():
    fake = FakeTavily({"results": [hit(published_date="2026-12-01", content="x" * 2000)]})
    out = search(fake).search("teams outage")
    assert fake.calls[0]["include_domains"] == list(OFFICIAL_DOMAINS) and fake.calls[0]["max_results"] == 5
    assert len(out) == 1 and out[0].domain == "learn.microsoft.com" and out[0].official and len(out[0].snippet) == 800
    assert out[0].published == "2026-12-01"


def test_falls_back_to_an_unrestricted_search_when_official_sites_return_nothing():
    fake = FakeTavily({"results": []}, {"results": [hit("https://forum.example.org/x")]})
    out = search(fake).search("obscure error")
    assert "include_domains" not in fake.calls[1] and len(fake.calls) == 2
    assert out[0].domain == "forum.example.org" and not out[0].official


def test_results_without_http_urls_are_dropped():
    fake = FakeTavily({"results": [hit("javascript:alert(1)"), hit("ftp://x"), hit("https://ok.example/p")]})
    assert [r.url for r in search(fake).search("q")] == ["https://ok.example/p"]


def test_client_errors_become_search_errors_without_leaking_details():
    fake = FakeTavily(RuntimeError("401 key tvly-SECRETSECRETSECRET1234567890"))
    with pytest.raises(SearchError) as e:
        search(fake).search("q")
    assert "tvly" not in str(e.value) and "RuntimeError" in str(e.value)


def test_missing_key_is_a_clear_search_error():
    with pytest.raises(SearchError) as e:
        TavilySearch(Settings(_env_file=None)).search("q")
    assert "TAVILY_API_KEY" in str(e.value)


def test_domain_helpers():
    assert domain_of("https://www.Support.Microsoft.com/x") == "support.microsoft.com"
    assert is_official("support.microsoft.com") and not is_official("microsoft.com.evil.example")
    assert not is_official("notmicrosoft.com")
