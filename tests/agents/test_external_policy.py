import pytest

from copilot.agents.gates import (asks_company_policy, check_citations, cited_ids, contains_secret, decide_external)
from copilot.tools.tavily import sanitize_external_query


@pytest.mark.parametrize("route,grade,question,allowed", [
    ("external_current", None, "Is Microsoft Teams down right now?", True),
    ("both", None, "Teams broke; is it us or Microsoft?", True),
    ("internal_it", None, "How do I connect to the VPN?", False),
    ("sensitive", None, "Procedure for rotating firewall credentials", False),
    ("internal_it", {"missing_is_public_product_knowledge": True}, "How do I mute myself in Teams?", True),
    ("internal_it", {"missing_is_public_product_knowledge": True, "company_specific_policy": True}, "x", False),
    # CHANGED: this row used to expect False. The grader's company_specific_policy flag is an LLM judgement and must
    # not overturn the classifier's outside-world route on its own (gemini-3.5-flash-lite set it for "is Teams down?").
    ("external_current", {"company_specific_policy": True}, "Is Teams down?", True),
    ("external_current", None, "Is our unreleased remote work policy published on Microsoft Learn?", False),
    ("both", None, "What is the company policy on installing Teams and is Teams down?", False),
    # the grader flag keeps blocking everywhere except external_current
    ("sensitive", {"company_specific_policy": True}, "Procedure for rotating firewall credentials", False),
    ("both", {"company_specific_policy": True}, "Teams broke; is it us or Microsoft?", False),
    ("internal_it", {"company_specific_policy": True}, "How do I connect to the VPN?", False),
    # the deterministic regex blocks on every route, even when the grader flag is false or the route is external_current
    ("external_current", {"company_specific_policy": False}, "Is our unreleased remote work policy published on Microsoft Learn?", False),
    ("external_current", {"company_specific_policy": True}, "Is the internal approval procedure for Teams published?", False),
])
def test_external_search_decision_table(route, grade, question, allowed):
    assert decide_external(route, grade, question).allowed is allowed


def test_an_ignored_grader_flag_is_explained_in_the_decision_reason():
    flagged = decide_external("external_current", {"company_specific_policy": True}, "Is Microsoft Teams down right now?")
    assert flagged.allowed and "ignored" in flagged.reason and "company_specific_policy" in flagged.reason
    plain = decide_external("external_current", None, "Is Microsoft Teams down right now?")
    assert plain.allowed and "ignored" not in plain.reason
    blocked = decide_external("sensitive", {"company_specific_policy": True}, "How do I rotate the firewall key?")
    assert not blocked.allowed and "company-specific" in blocked.reason        # nodes.abstain maps this text to internal_only


def test_company_policy_detector():
    assert asks_company_policy("What is our unreleased remote-work equipment policy?")
    assert asks_company_policy("What is the internal approval procedure for software?")
    assert not asks_company_policy("Is Microsoft Teams down right now?")
    assert not asks_company_policy("How do I mute in Teams?")


# ------------------------------------------------------------------ sanitizer
def test_sanitizer_removes_internal_identifiers():
    q = sanitize_external_query("Teams outage for jane.doe@northwind.example on 10.20.30.40 ticket INC123456 via vpn.northwind.example",
                                ("northwind.example",))
    assert not q.blocked
    for bad in ("jane", "10.20.30.40", "INC123456", "northwind"):
        assert bad not in q.query
    assert "Teams outage" in q.query and set(q.removed) >= {"email", "ip_address", "ticket_id"}


def test_sanitizer_refuses_queries_that_contain_credentials():
    q = sanitize_external_query("Teams login fails, my password: hunter2hunter2", ())
    assert q.blocked and q.query == "" and "credential" in q.reason


def test_sanitizer_blocks_when_nothing_is_left():
    assert sanitize_external_query("INC123456", ()).blocked
    assert sanitize_external_query("   ", ()).blocked


def test_sanitizer_keeps_public_vendor_error_codes():
    q = sanitize_external_query("Windows update error 0x80070643 on Windows 11", ("northwind.example",))
    assert not q.blocked and "0x80070643" in q.query


# ------------------------------------------------------------------ citations / output scan
def test_cited_ids_and_citation_checks():
    assert cited_ids("Do X [C1]. Also Y [C2, W1]. Again [C1].") == ["C1", "C2", "W1"]
    assert check_citations("Do X [C1].", ["C1"], {"C1"}, False) == []
    assert check_citations("Do X.", [], {"C1"}, False)                                       # no citation
    assert check_citations("Do X [C7].", ["C7"], {"C1"}, False)                              # unknown id
    assert check_citations("Do X [W1].", ["W1"], {"W1"}, True)                                # web not labeled
    assert check_citations("From external sources (web): X [W1].", ["W1"], {"W1"}, True) == []
    assert check_citations("A [C1] and B [W1]. web", ["C1", "W1"], {"C1", "W1"}, True)        # mixed needs both headings
    assert check_citations("From company documents: A [C1].\nFrom external sources (web): B [W1].", [], {"C1", "W1"}, True) == []


def test_output_scan():
    assert contains_secret("the password: hunter2hunter2")
    assert not contains_secret("Reset it in the self-service portal.")
