"""Pure UI helpers: safe rendering of untrusted text, citations, error wording, configuration."""
import re

import pytest

from copilot.ui.api_client import ApiClientError
from copilot.ui.config import DEFAULT_API_URL, UiConfig, UiConfigError, load_config, validate_api_url
from copilot.ui.messages import describe, friendly
from copilot.ui.render import (MAX_ANSWER_CHARS, abstain_label, citation_markdown, citations_markdown, evaluation_rows, md_escape,
                               outcome_badge, safe_answer_markdown, safe_url, trace_rows)


# ------------------------------------------------------------------------------------------------------ untrusted answer text
def test_images_are_removed_because_a_remote_image_is_fetched_automatically():
    out = safe_answer_markdown("Steps ![x](http://evil.example/pixel.png?leak=SECRET) done ![](https://e.example/a.png) ![r][ref]")
    assert "![" not in out and "evil.example" not in out and "e.example" not in out and "image removed" in out


def test_markdown_links_keep_their_words_but_lose_their_target():
    out = safe_answer_markdown("Open [the portal](http://evil.example/login) or [x](javascript:alert(1)) now")
    assert "the portal" in out and "evil.example" not in out and "javascript" not in out and "](" not in out


def test_autolinks_and_bare_urls_become_inert_code_not_clickable_links():
    out = safe_answer_markdown("See <https://example.com/a> and https://example.org/b, or ftp://x.example/file. <javascript:alert(1)>")
    assert "`https://example.com/a`" in out and "`https://example.org/b`," in out and "`ftp://x.example/file`." in out
    assert "<https" not in out and "<javascript" not in out and "`javascript:alert(1)`" in out


def test_raw_html_is_escaped_never_passed_on():
    out = safe_answer_markdown("<script>alert(1)</script> <img src=x onerror=alert(1)> <b>bold</b> <iframe src=//e.example>")
    assert "<" not in out and "&lt;script>" in out and "&lt;img" in out


def test_dollar_signs_are_escaped_so_they_are_not_typeset_as_math():
    assert safe_answer_markdown("It costs $5 and $10") == "It costs \\$5 and \\$10"


def test_code_spans_and_fences_are_left_exactly_as_written():
    text = "Run `net use \\\\srv\\share $env:X <b>` then:\n```\nping <host> && echo $HOME ![a](http://e.example)\n```\n"
    out = safe_answer_markdown(text)
    assert "`net use \\\\srv\\share $env:X <b>`" in out and "ping <host> && echo $HOME ![a](http://e.example)" in out


def test_citation_markers_formatting_and_ordinary_markdown_survive():
    text = "1. Open the client [C1].\n2. Press **Connect** [C2] and see [M1], [W1].\n- item"
    out = safe_answer_markdown(text)
    assert out == text


def test_reference_style_definitions_are_dropped():
    out = safe_answer_markdown("Click [here][1].\n\n[1]: http://evil.example/x \"title\"\n")
    assert "evil.example" not in out


def test_long_and_odd_inputs_are_bounded_and_never_raise():
    assert len(safe_answer_markdown("a" * (MAX_ANSWER_CHARS + 500))) == MAX_ANSWER_CHARS
    assert safe_answer_markdown(None) == "" and safe_answer_markdown(123) == "123"
    assert safe_answer_markdown("`" * 5000)  # unbalanced backticks


# ------------------------------------------------------------------------------------------------------ short strings and URLs
def test_md_escape_displays_everything_literally():
    out = md_escape("**bold** [a](http://x) # head :red[x] $y$ <b> `c` | _u_ \n  two   spaces")
    assert re.fullmatch(r"(?:[^\\*_\[\]()#:$<>`|]|\\.)*", out), out
    assert "two spaces" in out.replace("\\", "") and "\n" not in out
    assert md_escape(None) == "" and md_escape(5) == "5"


@pytest.mark.parametrize("url,ok", [
    ("https://example.com/a?b=c#d", True), ("http://example.com", True), ("http://localhost:8501/x", True),
    ("javascript:alert(1)", False), ("data:text/html,<script>", False), ("ftp://example.com/f", False), ("file:///etc/passwd", False),
    ("//example.com", False), ("https://user:pw@example.com", False), ("https://exa mple.com", False), ("https://e.example/a\nb", False),
    ("https://", False), ("", False), (None, False), (5, False), ("https://e.example/" + "a" * 2100, False),
])
def test_safe_url_accepts_only_plain_http_and_https(url, ok):
    assert (safe_url(url) is not None) is ok


def test_safe_url_encodes_characters_that_could_end_a_markdown_link():
    assert safe_url("https://e.example/a(b)c<d>") == "https://e.example/a%28b%29c%3Cd%3E"


# ------------------------------------------------------------------------------------------------------ citations
def test_internal_citation_names_document_section_and_page():
    line = citation_markdown({"id": "C1", "source_type": "internal", "document": "vpn_connection_guide.txt",
                              "section": "Connecting from Windows", "page": 2})
    assert line.startswith("**\\[C1\\]**") and "vpn\\_connection\\_guide\\.txt" in line
    assert "*Connecting from Windows*" in line and "page 2" in line


def test_memory_citation_never_shows_the_remembered_text():
    line = citation_markdown({"id": "M1", "source_type": "memory", "memory_id": 7, "category": "device_os"})
    assert "M1" in line and "told me earlier" in line and "device\\_os" in line


def test_web_citation_is_a_link_only_for_http_urls_and_the_title_cannot_break_out():
    ok = citation_markdown({"id": "W1", "source_type": "external", "url": "https://learn.microsoft.com/status", "title": "M365 status",
                            "domain": "learn.microsoft.com"})
    assert "](https://learn.microsoft.com/status)" in ok and "web" in ok
    evil = citation_markdown({"id": "W2", "source_type": "external", "url": "https://e.example/p", "domain": "e.example",
                              "title": "x](javascript:alert(1)) [y"})
    assert "](javascript" not in evil and "\\]\\(javascript" in evil
    bad = citation_markdown({"id": "W3", "source_type": "external", "url": "javascript:alert(1)", "title": "Click me"})
    assert "](" not in bad and "unsupported address" in bad


def test_unknown_or_malformed_citations_do_not_crash():
    assert citation_markdown({"id": "Z9"}).endswith("source")
    assert citations_markdown([{"id": "C1", "source_type": "internal"}, "junk", None, 5]) == ["**\\[C1\\]** document"]


def test_badges_and_abstain_labels():
    assert "green" in outcome_badge("answered") and "orange" in outcome_badge("abstained") and "red" in outcome_badge("refused")
    assert "weird" in outcome_badge("weird") and "[" not in outcome_badge("a](b")[len(":gray-badge["):-1]
    assert abstain_label("no_evidence") and abstain_label("credential_request") and abstain_label("unknown_x") is None
    assert abstain_label(None) is None


# ------------------------------------------------------------------------------------------------------ trace and evaluation tables
def test_trace_rows_summarise_without_dumping_lists():
    rows = trace_rows([{"node": "private_retrieve", "duration_ms": 640.04, "summary": {"candidates": 22, "evidence": [{"a": 1}, {"b": 2}],
                                                                                      "mode": "hybrid", "llm_called": False}},
                       {"node": "x", "summary": {"text": "t" * 500}}, "junk", {"node": "bare"}])
    assert rows[0] == {"step": "private_retrieve", "ms": 640.0, "details": "candidates=22; evidence=2 items; mode=hybrid; llm_called=false"}
    assert len(rows[1]["details"]) <= 300 and rows[2] == {"step": "bare", "ms": 0.0, "details": ""} and len(rows) == 3


def test_evaluation_rows_pick_the_headline_metrics():
    rows = evaluation_rows({"bm25": {"overall": {"mrr": 0.859, "hit@1": 0.77, "recall@1": 0.76, "recall@3": 0.92, "recall@5": 0.97,
                                                 "ndcg@5": 0.88}, "n_ranked_questions": 44, "latency_ms": {"p50": 1.2}}})
    assert rows == [{"mode": "bm25", "questions": 44, "MRR": 0.859, "hit@1": 0.77, "recall@1": 0.76, "recall@3": 0.92, "recall@5": 0.97,
                     "nDCG@5": 0.88, "p50 ms": 1.2}]


# ------------------------------------------------------------------------------------------------------ friendly errors
def err(status, code, **kw):
    return ApiClientError(status, code, "server text that is not shown", **kw)


@pytest.mark.parametrize("status,code", [(401, "unauthorized"), (403, "forbidden"), (403, "thread_forbidden"), (404, "not_found"),
                                         (422, "validation_error"), (413, "too_large"), (415, "unsupported_type"), (429, "rate_limited"),
                                         (503, "server_busy"), (429, "llm_quota_exhausted"), (429, "llm_rate_limited"),
                                         (503, "llm_unavailable"), (504, "llm_timeout"), (503, "llm_not_configured"),
                                         (502, "llm_invalid_output"), (500, "internal_error"), (0, "unreachable"), (0, "timeout")])
def test_every_known_code_has_a_sentence_and_quotes_the_reference(status, code):
    f = friendly(err(status, code, request_id="0123456789abcdef"))
    assert f.headline and f.advice and "Reference: 0123456789abcdef" in f.text() and "server text" not in f.text()
    assert describe(code)[0] == f.headline


def test_retry_after_is_spelled_out_and_only_transient_errors_are_retryable():
    f = friendly(err(503, "llm_unavailable", retry_after=30, request_id="r" * 16))
    assert "about 30 seconds" in f.text() and f.retryable
    assert friendly(err(429, "rate_limited", retry_after=60)).retry_after == 60
    for code, status in (("forbidden", 403), ("not_found", 404), ("validation_error", 422), ("thread_forbidden", 403)):
        assert not friendly(err(status, code)).retryable


def test_only_a_401_signs_the_person_out():
    assert friendly(err(401, "unauthorized")).sign_out
    assert not any(friendly(err(s, c)).sign_out for s, c in ((403, "forbidden"), (503, "llm_unavailable"), (0, "unreachable")))


def test_unknown_codes_fall_back_to_the_status_class_and_field_names_are_listed():
    assert friendly(err(503, "brand_new_code")).headline == "The service is temporarily unavailable."
    assert friendly(err(418, "teapot")).headline == "The request failed."
    f = friendly(err(422, "validation_error", details=[{"field": "department", "problem": "bad", "type": "invalid"}, {"field": "access_level"}]))
    assert f.fields == ("department", "access_level") and "department, access_level" in f.text()


# ------------------------------------------------------------------------------------------------------ configuration
def test_default_and_environment_configuration():
    assert load_config({}).api_base_url == DEFAULT_API_URL == "http://127.0.0.1:8000"
    # Phase 8: the default is above the slowest answer seen live (302 s) and the 900 s cap is unchanged
    assert load_config({}).chat_timeout_s == UiConfig().chat_timeout_s == 330.0
    assert load_config({"COPILOT_UI_CHAT_TIMEOUT_S": "900"}).chat_timeout_s == 900
    with pytest.raises(UiConfigError):
        load_config({"COPILOT_UI_CHAT_TIMEOUT_S": "901"})
    cfg = load_config({"COPILOT_API_URL": "http://localhost:9000/", "COPILOT_UI_CHAT_TIMEOUT_S": "60", "COPILOT_UI_MAX_UPLOAD_MB": "5"})
    assert cfg.api_base_url == "http://localhost:9000" and cfg.chat_timeout_s == 60 and cfg.max_upload_mb == 5
    assert cfg.api_host == "localhost:9000"


@pytest.mark.parametrize("url", ["", "ftp://x.example", "127.0.0.1:8000", "http://", "http://user:pw@host:8000", "http://h:8000/api",
                                 "http://h:8000?x=1", "http://h:8000#frag", "javascript:alert(1)", "file:///c:/x"])
def test_bad_api_urls_are_rejected(url):
    with pytest.raises(UiConfigError):
        validate_api_url(url)


@pytest.mark.parametrize("name,value", [("COPILOT_UI_CHAT_TIMEOUT_S", "abc"), ("COPILOT_UI_CHAT_TIMEOUT_S", "0"),
                                        ("COPILOT_UI_MAX_UPLOAD_MB", "-3"), ("COPILOT_UI_MAX_UPLOAD_MB", "9999")])
def test_bad_numbers_are_rejected(name, value):
    with pytest.raises(UiConfigError):
        load_config({name: value})
