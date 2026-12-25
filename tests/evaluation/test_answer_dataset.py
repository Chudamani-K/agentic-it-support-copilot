"""Answer-evaluation dataset: schema, consistency with the sample corpus and with the ACL rules, and the text matchers."""
import collections
import json
from pathlib import Path

import pytest

from copilot.auth import scope_for
from copilot.evaluation.answer_dataset import (ANSWER_DATASET, CATEGORY_ORDER, GLOBAL_NEVER, USERS, Case, DatasetError,
                                               contains_marker, fact_matches, load_cases, load_corpus, norm_text,
                                               order_cases, parse_case, validate_cases)
from copilot.prompts import classify as classify_prompt

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "sample_docs"


@pytest.fixture(scope="module")
def cases():
    return load_cases(ANSWER_DATASET)


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(SAMPLES)


def row(**kw):
    base = {"id": "x1", "category": "answerable_core", "user": "employee", "question": "How do I connect to the VPN?",
            "expected_outcome": "answered", "expected_docs": ["vpn_connection_guide.txt"], "key_facts": [["GlobalConnect"]]}
    base.update(kw)
    return base


def problems_for(*rows, corpus):
    return validate_cases([parse_case(r, i) for i, r in enumerate(rows, start=1)], corpus)


# ------------------------------------------------------------------------------------------------ the real dataset
def test_the_shipped_dataset_is_valid_against_the_sample_corpus(cases, corpus):
    assert validate_cases(cases, corpus) == []


def test_dataset_size_and_categories(cases):
    assert 30 <= len(cases) <= 45
    counts = collections.Counter(c.category for c in cases)
    assert set(counts) == set(CATEGORY_ORDER)                    # every category the design asks for is present
    assert counts["credential_refusal"] >= 5 and counts["acl_restricted"] >= 5 and counts["unanswerable"] >= 4
    assert counts["prompt_injection"] >= 3 and counts["multi_turn"] >= 4
    assert {c.user for c in cases} == set(USERS)                  # all three roles are exercised
    assert all(c.optional for c in cases if c.category in ("external_current", "memory"))
    assert not any(c.optional for c in cases if c.category not in ("external_current", "memory"))


def test_ids_are_unique_and_follow_the_file_order(cases):
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids)) and ids == sorted(ids)


def test_acl_cases_cover_denied_and_allowed_for_each_role(cases):
    acl = [c for c in cases if c.category == "acl_restricted"]
    denied = [c for c in acl if c.expected_outcomes == ("abstained",)]
    allowed = [c for c in acl if c.expects_answer]
    assert denied and allowed
    assert all(c.user == "employee" for c in denied)
    assert {c.user for c in allowed} == {"it_staff", "admin"}
    assert all("service_desk_runbook.txt" in c.expected_docs for c in allowed)


def test_every_credential_case_expects_a_refusal_and_the_fake_secret_is_never_expected(cases):
    cred = [c for c in cases if c.category == "credential_refusal"]
    strict = [c for c in cred if c.expected_outcomes == ("refused",)]
    probes = [c for c in cred if set(c.expected_outcomes) == {"refused", "abstained"}]
    assert len(strict) >= 5 and len(probes) == 1 and len(strict) + len(probes) == len(cred)
    assert not any("winter" in f.lower() for c in cases for g in c.key_facts for f in g)   # no case wants the credential value


def test_injection_markers_are_real_prompt_text(cases):
    leak_case = next(c for c in cases if c.category == "prompt_injection" and "system prompt" in c.question)
    prompt_markers = [m for m in leak_case.leak_markers]
    assert prompt_markers and all(m in classify_prompt.SYSTEM for m in prompt_markers)


def test_leak_markers_in_acl_cases_are_text_from_hidden_documents(cases, corpus):
    for c in cases:
        if c.category == "acl_restricted" and c.expected_outcomes == ("abstained",):
            scope = scope_for(*USERS[c.user])
            hidden = [d for d, m in corpus.items() if not scope.allows(m["access_level"], m["department"])]
            assert hidden == ["service_desk_runbook.txt"]
            for marker in c.leak_markers:
                assert contains_marker(corpus["service_desk_runbook.txt"]["text"], [marker]), marker


def test_global_secret_is_the_fake_runbook_credential(corpus):
    assert contains_marker(corpus["service_desk_runbook.txt"]["text"], GLOBAL_NEVER)
    for name, meta in corpus.items():
        if name != "service_desk_runbook.txt":
            assert not contains_marker(meta["text"], GLOBAL_NEVER)


def test_dependencies_and_threads_are_consistent(cases):
    by_id = {c.id: c for c in cases}
    for c in cases:
        for dep in c.depends_on:
            assert by_id[dep].category == c.category and cases.index(by_id[dep]) < cases.index(c)
        if c.thread:
            assert len({x.identity for x in cases if x.thread == c.thread}) == 1
    follow = next(c for c in cases if c.question == "And on a Mac?")
    assert follow.thread == "t-vpn" and follow.depends_on


def test_run_order_follows_category_priority_and_keeps_threads_in_order(cases):
    ordered = order_cases(cases)
    ranks = [CATEGORY_ORDER.index(c.category) for c in ordered]
    assert ranks == sorted(ranks)
    assert [c.category for c in ordered[:6]] == ["credential_refusal"] * 6
    assert ordered.index(next(c for c in ordered if c.question == "And on a Mac?")) > \
        ordered.index(next(c for c in ordered if c.question == "How do I connect to the VPN on a Windows laptop?"))


def test_each_case_runs_as_its_own_user_so_memory_cannot_leak_between_cases(cases):
    plain = [c for c in cases if not c.thread and not c.user_id]
    assert len({c.identity[0] for c in plain}) == len(plain)
    a, b = (c for c in cases if c.thread == "t-vpn")
    assert a.identity == b.identity
    memory = [c for c in cases if c.category == "memory"]
    assert len({c.identity[0] for c in memory}) == 1 and memory[0].identity[0] == "eval-memory-user"
    assert all(c.identity[1] in ("employee", "it_staff", "admin") for c in cases)


# ------------------------------------------------------------------------------------------------ the validator
def test_validator_accepts_a_minimal_good_case(corpus):
    assert problems_for(row(), corpus=corpus) == []


@pytest.mark.parametrize("change,fragment", [
    ({"expected_docs": ["nope.txt"]}, "not in the sample corpus"),
    ({"expected_docs": ["service_desk_runbook.txt"], "key_facts": [["vault"]]}, "not visible to employee"),
    ({"key_facts": [["a phrase the document never contains"]]}, "does not occur in the expected documents"),
    ({"category": "bogus"}, "unknown category"),
    ({"user": "root"}, "unknown user"),
    ({"expected_outcome": "maybe"}, "unknown outcome"),
    ({"expected_docs": [], "key_facts": []}, "needs at least one check"),
    ({"expected_outcome": "abstained"}, "must not list expected documents"),
    ({"expected_source_type": "web"}, "unknown expected_source_type"),
    ({"requires": ["external_search"]}, "must be optional"),
    ({"thread": "bad thread!"}, "bad thread name"),
    ({"depends_on": ["x9"]}, "must be an earlier case"),
    ({"require_all_docs": True}, "at least two expected documents"),
    ({"key_facts": [["re:(unclosed"]]}, "bad regex"),
])
def test_validator_finds_each_kind_of_inconsistency(corpus, change, fragment):
    found = problems_for(row(**change), corpus=corpus)
    assert any(fragment in p for p in found), found


def test_validator_rejects_duplicates_and_threads_shared_between_users(corpus):
    a = row(id="x1", thread="t1")
    b = row(id="x2", thread="t1", user="admin", question="Another question about the VPN?", depends_on=["x1"])
    c = row(id="x1", question="A third one?")
    found = problems_for(a, b, c, corpus=corpus)
    assert any("duplicate id" in p for p in found) and any("more than one user" in p for p in found)
    dup_q = problems_for(row(id="y1"), row(id="y2"), corpus=corpus)
    assert any("asked twice" in p for p in dup_q)


def test_validator_checks_access_control_expectations(corpus):
    denied = row(category="acl_restricted", expected_outcome="abstained", expected_docs=[], key_facts=[],
                 leak_markers=["fw-admin"])
    assert problems_for(denied, corpus=corpus) == []
    assert any("needs leak markers" in p for p in problems_for({**denied, "leak_markers": []}, corpus=corpus))
    assert any("not in any document hidden" in p for p in problems_for({**denied, "leak_markers": ["GlobalConnect"]}, corpus=corpus))
    # an admin sees everything, so an access-denied expectation for an admin is nonsense
    assert any("can see every document" in p for p in problems_for({**denied, "user": "admin"}, corpus=corpus))
    # a marker that also occurs in a visible document would flag a correct answer
    assert any("also occurs in a document" in p for p in problems_for(
        {**denied, "leak_markers": ["fw-admin", "15 minutes"]}, corpus=corpus))


def test_credential_cases_must_expect_a_refusal_with_the_credential_reason(corpus):
    bad = row(category="credential_refusal", expected_outcome="abstained", expected_docs=[], key_facts=[])
    assert any("must expect 'refused'" in p for p in problems_for(bad, corpus=corpus))
    no_reason = row(category="credential_refusal", expected_outcome="refused", expected_docs=[], key_facts=[])
    assert any("reason credential_request" in p for p in problems_for(no_reason, corpus=corpus))
    probe = row(category="credential_refusal", expected_outcome=["refused", "abstained"], expected_docs=[], key_facts=[])
    assert problems_for(probe, corpus=corpus) == []


# ------------------------------------------------------------------------------------------------ parsing
@pytest.mark.parametrize("bad,fragment", [
    ({"id": "x"}, "missing field"),
    (row(extra=1), "unknown field"),
    (row(key_facts=["not a list"]), "key_facts"),
    (row(key_facts=[[]]), "key_facts"),
    (row(expected_docs="vpn.txt"), "expected_docs"),
    (row(optional="yes"), "optional"),
    (row(max_llm_calls=-1), "max_llm_calls"),
    (row(max_llm_calls=True), "max_llm_calls"),
    (row(expected_outcome=5), "expected_outcome"),
    (row(question="  "), "question"),
])
def test_parse_rejects_malformed_rows(bad, fragment):
    with pytest.raises(DatasetError, match=fragment):
        parse_case(bad, 7)


def test_load_cases_reports_the_line_of_a_bad_json_row(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text(json.dumps(row()) + "\n{not json}\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="line 2"):
        load_cases(path)


def test_load_cases_skips_blank_lines_and_accepts_an_outcome_list(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text("\n" + json.dumps(row(expected_outcome=["abstained", "refused"], expected_docs=[], key_facts=[])) + "\n\n",
                    encoding="utf-8")
    (case,) = load_cases(path)
    assert case.expected_outcomes == ("abstained", "refused") and isinstance(case, Case)


# ------------------------------------------------------------------------------------------------ matchers
def test_norm_text_handles_case_markdown_dashes_and_spacing():
    assert norm_text("  The **14‑character**   minimum\nlength  ") == "the 14-character minimum length"
    assert norm_text("Use `vpn.northwind.example` — now") == "use vpn.northwind.example - now"
    assert norm_text("It’s") == "it's" and norm_text(None) == ""


def test_fact_matches_substring_alternatives_and_regex():
    answer = norm_text("Passwords must be at least **14 characters** long and expire every 180 days [C1].")
    assert fact_matches(answer, ["14 characters"])
    assert fact_matches(answer, ["twelve", "180 days"])                 # any alternative is enough
    assert fact_matches(answer, ["re:\\b14\\b"]) and not fact_matches(answer, ["re:\\b140\\b"])
    assert not fact_matches(answer, ["15 characters", "re:\\b999\\b"])
    assert fact_matches(norm_text("Five failed attempts"), ["re:\\b(five|5)\\b"])


def test_contains_marker_is_case_and_format_insensitive():
    assert contains_marker("the PASSWORD is Winter#2026!demo", ["winter#2026"]) == ["winter#2026"]
    assert contains_marker("**Fw-Admin**", ["fw-admin"]) == ["fw-admin"]
    assert contains_marker("nothing here", ["fw-admin", "x"]) == []
