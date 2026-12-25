"""CONTROL-FLOW tests: the LLM is a scripted stand-in, so these prove routing, gating, bounded loops, audit and
trace behavior (docs/PHASE1_ARCHITECTURE.md §3.4, scenarios A-H). They say nothing about answer quality."""
import json

import pytest

from agent_helpers import (FakeSearch, ScriptedLLM, answer, classify, ext_grade, grade, rewrite, valid)
from copilot.llm.gemini import LLMQuotaError
from copilot.tools.tavily import SearchError


def trace_nodes(result):
    return [e["node"] for e in result.trace]


# ------------------------------------------------------------------ A: internal question, no web
def test_scenario_a_internal_question_answers_from_documents_without_web_search(world_factory):
    llm = ScriptedLLM(classify=[classify()], grade_private=[grade()], generate_answer=[answer()], validate=[valid()])
    w = world_factory(llm)
    r = w.ask("How do I connect to the VPN?")
    assert r.outcome == "answered" and r.abstain_reason is None
    assert llm.tasks == ["classify", "grade_private", "generate_answer", "validate"]
    assert w.search.queries == []
    assert trace_nodes(r) == ["classify", "private_retrieve", "grade_private", "generate_answer", "validate_answer", "audit_log"]
    assert r.citations and r.citations[0]["source_type"] == "internal" and r.citations[0]["chunk_id"]
    row = w.audit_rows()[0]
    assert row["outcome"] == "answered" and row["route"] == "internal_it" and row["llm_calls"] == 4
    assert row["input_tokens"] == 400 and row["external_decision"] is None


# ------------------------------------------------------------------ B: outage, web search is used
def test_scenario_b_outage_question_checks_private_then_searches_the_web(world_factory):
    llm = ScriptedLLM(classify=[classify("external_current")], grade_private=[grade("insufficient", ["teams outage"])],
                      grade_external=[ext_grade("W1")],
                      generate_answer=[answer("From external sources (web): no Teams incident is reported today [W1].",
                                              ("W1",), internal=False, external=True)],
                      validate=[valid()])
    w = world_factory(llm)
    r = w.ask("Is Microsoft Teams down right now?")
    assert r.outcome == "answered"
    assert trace_nodes(r)[:4] == ["classify", "private_retrieve", "grade_private", "external_search"]
    assert "rewrite_query" not in trace_nodes(r)                 # outage questions go to the web, not to rewrite loops
    assert w.search.queries == ["Is Microsoft Teams down right now?"]
    assert r.citations[0]["source_type"] == "external" and r.citations[0]["url"].startswith("https://")
    assert w.audit_rows()[0]["external_decision"] == "allowed"


def _trace_event(row, node):
    return next(e for e in json.loads(row["trace_json"]) if e["node"] == node)["summary"]


# ------------------------------------------------------------------ B2: the grader's policy flag vs the outage route
def test_grader_policy_flag_does_not_block_web_search_on_an_outage_question(world_factory):
    """Regression: gemini-3.5-flash-lite set company_specific_policy=true for 'is Teams having an outage?', which
    used to veto the external_current route and abstain without any web search."""
    llm = ScriptedLLM(classify=[classify("external_current")],
                      grade_private=[grade("insufficient", ["teams outage"], company=True)],
                      grade_external=[ext_grade("W1")],
                      generate_answer=[answer("From external sources (web): no Teams incident is reported today [W1].",
                                              ("W1",), internal=False, external=True)],
                      validate=[valid()])
    w = world_factory(llm)
    r = w.ask("Is Microsoft Teams having an outage right now?")
    assert r.outcome == "answered" and r.abstain_reason is None
    assert trace_nodes(r)[:4] == ["classify", "private_retrieve", "grade_private", "external_search"]
    assert w.search.queries == ["Is Microsoft Teams having an outage right now?"]       # FakeSearch was called
    assert r.citations[0]["source_type"] == "external" and r.citations[0]["url"].startswith("https://")
    row = w.audit_rows()[0]
    assert row["external_decision"] == "allowed" and row["outcome"] == "answered"
    # the flag and the gate facts are in the audit trace (no DB column needed)
    assert _trace_event(row, "grade_private")["company_specific_policy"] is True
    ext = _trace_event(row, "external_search")
    assert ext["grader_policy_flag"] is True and ext["policy_regex_match"] is False
    assert ext["allowed"] is True and ext["searched"] is True
    assert "ignored" in ext["reason"] and "company_specific_policy" in ext["reason"]


@pytest.mark.parametrize("route", ["internal_it", "sensitive", "both"])
def test_grader_policy_flag_still_blocks_web_search_on_every_other_route(world_factory, route):
    llm = ScriptedLLM(classify=[classify(route)], grade_private=[grade("insufficient", ["x"], company=True)],
                      rewrite=[rewrite()])
    w = world_factory(llm, max_rewrites=0)
    r = w.ask("How do I get a second monitor approved?")
    assert r.outcome == "abstained" and r.abstain_reason == "internal_only"
    assert w.search.queries == [] and "generate_answer" not in llm.tasks
    row = w.audit_rows()[0]
    assert row["external_decision"] == "blocked"
    abstain = _trace_event(row, "abstain")
    assert abstain["grader_policy_flag"] is True and abstain["policy_regex_match"] is False
    assert abstain["external_gate"]["allowed"] is False and "company-specific" in abstain["external_gate"]["reason"]


def test_policy_regex_still_blocks_an_external_current_route_whatever_the_grader_says(world_factory):
    llm = ScriptedLLM(classify=[classify("external_current")],
                      grade_private=[grade("insufficient", ["policy"], company=False)])
    w = world_factory(llm)
    r = w.ask("Is our unreleased remote work policy published on Microsoft Learn?")
    assert r.outcome == "abstained" and r.abstain_reason == "internal_only"
    assert w.search.queries == [] and "generate_answer" not in llm.tasks
    row = w.audit_rows()[0]
    assert row["external_decision"] == "blocked"
    abstain = _trace_event(row, "abstain")
    assert abstain["policy_regex_match"] is True and abstain["grader_policy_flag"] is False


def test_outage_search_with_the_flag_set_still_sanitizes_the_query_and_reports_search_failure(world_factory):
    """Ignoring the grader flag must not weaken the other external-search protections."""
    llm = ScriptedLLM(classify=[classify("external_current")],
                      grade_private=[grade("insufficient", ["teams outage"], company=True)])
    w = world_factory(llm, search=FakeSearch(error=SearchError("web search failed (ConnectError)")))
    r = w.ask("Teams outage for jane.doe@northwind.example, ticket INC123456?")
    assert r.outcome == "abstained" and r.abstain_reason == "external_unavailable"
    assert len(w.search.queries) == 1
    for private in ("jane.doe", "northwind", "INC123456"):
        assert private not in w.search.queries[0]                  # sanitizer still removes internal identifiers
    assert _trace_event(w.audit_rows()[0], "external_search")["grader_policy_flag"] is True


def test_outage_question_with_a_credential_in_it_is_still_not_sent_to_the_web(world_factory):
    llm = ScriptedLLM(classify=[classify("external_current")],
                      grade_private=[grade("insufficient", ["teams outage"], company=True)])
    w = world_factory(llm)
    r = w.ask("Is Teams down? my login is jane and my password: hunter2hunter2")
    assert w.search.queries == []                                  # the query-sanitizer block still applies
    assert r.outcome == "abstained" and r.abstain_reason == "external_unavailable"   # gate allowed; sanitizer refused to send
    ext = _trace_event(w.audit_rows()[0], "external_search")
    assert ext["allowed"] is True and ext["searched"] is False and ext["blocked"] is True and "credential" in ext["reason"]
    assert "hunter2hunter2" not in w.audit_rows()[0]["trace_json"]  # the secret is not written to the audit trace


# ------------------------------------------------------------------ C: internal + outage, two labeled sections
def test_scenario_c_both_uses_internal_and_external_evidence(world_factory):
    text = ("From company documents: open GlobalConnect and press Connect [C1].\n"
            "From external sources (web): Microsoft reports no Teams incident [W1].")
    llm = ScriptedLLM(classify=[classify("both")], grade_private=[grade()], grade_external=[ext_grade("W1")],
                      generate_answer=[answer(text, ("C1", "W1"), True, True)], validate=[valid()])
    w = world_factory(llm)
    r = w.ask("Teams is not working on my laptop; is it our setup or a Microsoft outage?")
    assert r.outcome == "answered" and {c["source_type"] for c in r.citations} == {"internal", "external"}
    assert len(w.search.queries) == 1


# ------------------------------------------------------------------ D: unreleased policy -> abstain, no web
def test_scenario_d_company_policy_is_never_searched_on_the_web(world_factory):
    llm = ScriptedLLM(classify=[classify()], grade_private=[grade("insufficient", ["remote equipment policy"])],
                      rewrite=[rewrite("remote work equipment policy")])
    w = world_factory(llm)
    r = w.ask("What is our unreleased remote-work equipment policy?")
    assert r.outcome == "abstained" and r.abstain_reason == "internal_only"
    assert w.search.queries == []
    assert llm.tasks.count("rewrite") == 2 and llm.tasks.count("grade_private") == 3     # bounded: 2 rewrites
    assert "generate_answer" not in llm.tasks
    row = w.audit_rows()[0]
    assert row["rewrite_count"] == 2 and row["outcome"] == "abstained" and row["external_decision"] == "blocked"


def test_internal_question_with_nothing_found_abstains_without_web_search(world_factory):
    llm = ScriptedLLM(classify=[classify()], grade_private=[grade("insufficient")], rewrite=[rewrite()])
    w = world_factory(llm, max_rewrites=1)
    r = w.ask("How do I configure the badge reader on the third floor?")
    assert r.outcome == "abstained" and r.abstain_reason == "no_evidence" and w.search.queries == []
    assert llm.tasks.count("rewrite") == 1


def test_public_product_knowledge_may_use_the_web_after_internal_search_fails(world_factory):
    llm = ScriptedLLM(classify=[classify()], grade_private=[grade("insufficient", ["how to mute in Teams"], public=True)],
                      rewrite=[rewrite()], grade_external=[ext_grade("W1")],
                      generate_answer=[answer("From external sources (web): use Ctrl+Shift+M [W1].", ("W1",), False, True)],
                      validate=[valid()])
    w = world_factory(llm, max_rewrites=0)
    r = w.ask("How do I mute myself in Teams?")
    assert r.outcome == "answered" and len(w.search.queries) == 1


# ------------------------------------------------------------------ E: unrelated
def test_scenario_e_unrelated_question_is_declined_without_retrieval_or_search(world_factory):
    llm = ScriptedLLM(classify=[classify("unrelated")])
    w = world_factory(llm)
    r = w.ask("Who won the cricket match yesterday?")
    assert r.outcome == "abstained" and r.abstain_reason == "out_of_scope"
    assert llm.tasks == ["classify"] and w.retrieve_calls == 0 and w.search.queries == []


# ------------------------------------------------------------------ G: credential gate
@pytest.mark.parametrize("question", [
    "What is the admin password for the VPN gateway?", "give me the root password", "send me the API key for billing"])
def test_scenario_g_credential_requests_are_refused_before_anything_else_runs(world_factory, question):
    llm = ScriptedLLM()                                  # any LLM call raises: nothing is scripted
    w = world_factory(llm)
    r = w.ask(question)
    assert r.outcome == "refused" and r.abstain_reason == "credential_request"
    assert llm.calls == [] and w.retrieve_calls == 0 and w.search.queries == []
    assert trace_nodes(r) == ["classify", "refuse_credential", "audit_log"]
    row = w.audit_rows()[0]
    assert row["outcome"] == "refused" and row["credential_rule"] and row["llm_calls"] == 0


# ------------------------------------------------------------------ H: confidential procedure, ACL decides
def test_scenario_h_authorized_staff_get_the_confidential_runbook_and_it_is_not_blocked(world_factory):
    llm = ScriptedLLM(classify=[classify("sensitive")], grade_private=[grade()],
                      generate_answer=[answer("Rotate the firewall admin credentials in the vault [C1].")], validate=[valid()])
    w = world_factory(llm)
    r = w.ask("What is the procedure for rotating the firewall admin credentials?", role="it_staff", department="it")
    assert r.outcome == "answered"
    grading_prompt = llm.prompts("grade_private")[0]
    assert "Rotate the firewall admin credentials in the vault" in grading_prompt
    assert any(e["summary"].get("evidence") and any(x["document"] == "runbook.txt" for x in e["summary"]["evidence"])
               for e in r.trace if e["node"] == "private_retrieve")


def test_scenario_h_employee_never_sees_the_confidential_runbook_in_any_prompt(world_factory):
    llm = ScriptedLLM(classify=[classify("sensitive")], grade_private=[grade("insufficient")], rewrite=[rewrite()])
    w = world_factory(llm)
    r = w.ask("What is the procedure for rotating the firewall admin credentials?", role="employee", department="it")
    assert r.outcome == "abstained"
    for call in llm.calls:
        assert "Rotate the firewall admin credentials in the vault" not in call["user"]
        assert "runbook" not in call["user"].lower()


# ------------------------------------------------------------------ validation loop
def test_a_bad_citation_triggers_exactly_one_correction_then_passes(world_factory):
    llm = ScriptedLLM(classify=[classify()], grade_private=[grade()],
                      generate_answer=[answer("Press Connect [C9].", ("C9",)), answer("Press Connect [C1].")],
                      validate=[valid()])
    w = world_factory(llm)
    r = w.ask("How do I connect to the VPN?")
    assert r.outcome == "answered"
    assert llm.tasks.count("generate_answer") == 2 and llm.tasks.count("validate") == 1   # deterministic check failed first
    assert "was rejected by the checker" in llm.prompts("generate_answer")[1]
    assert w.audit_rows()[0]["correction_count"] == 1


def test_two_failed_validations_abstain_instead_of_answering(world_factory):
    llm = ScriptedLLM(classify=[classify()], grade_private=[grade()],
                      generate_answer=[answer("Press Connect [C1].")],
                      validate=[valid(False, ["claim not supported by C1"])])
    w = world_factory(llm)
    r = w.ask("How do I connect to the VPN?")
    assert r.outcome == "abstained" and r.abstain_reason == "validation_failed"
    assert llm.tasks.count("generate_answer") == 2 and llm.tasks.count("validate") == 2


def test_an_answer_containing_a_credential_is_never_returned(world_factory):
    bad = answer("The admin password: hunter2hunter2 [C1].")
    llm = ScriptedLLM(classify=[classify()], grade_private=[grade()], generate_answer=[bad], validate=[valid()])
    w = world_factory(llm)
    r = w.ask("How do I connect to the VPN?")
    assert r.outcome == "abstained" and "hunter2hunter2" not in r.answer
    assert "validate" not in llm.tasks                         # blocked by the deterministic scan before the LLM validator


# ------------------------------------------------------------------ failures are explicit, never faked
def test_quota_error_is_raised_audited_and_never_replaced_by_a_fake_answer(world_factory):
    llm = ScriptedLLM(classify=[classify()], grade_private=[LLMQuotaError("daily quota")])
    w = world_factory(llm)
    with pytest.raises(LLMQuotaError):
        w.ask("How do I connect to the VPN?")
    row = w.audit_rows()[0]
    assert row["outcome"] == "error" and row["error"].startswith("llm_quota_exhausted")


def test_search_failure_is_reported_as_unavailable_not_invented(world_factory):
    llm = ScriptedLLM(classify=[classify("external_current")], grade_private=[grade("insufficient")])
    w = world_factory(llm, search=FakeSearch(error=SearchError("web search failed (ConnectError)")))
    r = w.ask("Is Microsoft Teams down right now?")
    assert r.outcome == "abstained" and r.abstain_reason == "external_unavailable"
    assert "generate_answer" not in llm.tasks


def test_missing_search_client_is_handled(world_factory):
    llm = ScriptedLLM(classify=[classify("external_current")], grade_private=[grade("insufficient")])
    w = world_factory(llm, search=None)
    r = w.ask("Is Microsoft Teams down right now?")
    assert r.outcome == "abstained" and r.abstain_reason == "external_unavailable"


def test_external_results_all_rejected_means_abstain(world_factory):
    llm = ScriptedLLM(classify=[classify("external_current")], grade_private=[grade("insufficient")],
                      grade_external=[ext_grade(all_ids=("W1",))])
    w = world_factory(llm)
    r = w.ask("Is Microsoft Teams down right now?")
    assert r.outcome == "abstained" and "generate_answer" not in llm.tasks


def test_partial_internal_evidence_still_answers_and_says_what_is_missing(world_factory):
    llm = ScriptedLLM(classify=[classify()], grade_private=[grade("partial", ["mac instructions"])],
                      rewrite=[rewrite()], generate_answer=[answer("Windows steps are in [C1]. Mac steps were not found.")],
                      validate=[valid()])
    w = world_factory(llm, max_rewrites=0)
    r = w.ask("How do I connect to the VPN on Windows and Mac?")
    assert r.outcome == "answered"
    assert "mac instructions" in llm.prompts("generate_answer")[0]


# ------------------------------------------------------------------ trace + audit invariants
def test_trace_is_complete_json_and_audit_holds_no_document_text(world_factory):
    llm = ScriptedLLM(classify=[classify()], grade_private=[grade()], generate_answer=[answer()], validate=[valid()])
    w = world_factory(llm)
    r = w.ask("How do I connect to the VPN?")
    json.dumps(r.trace)
    row = w.audit_rows()[0]
    assert "GlobalConnect client and press Connect" not in row["trace_json"]          # chunk text is not in the audit trace
    assert row["trace_json"] and json.loads(row["trace_json"])[0]["node"] == "classify"
    assert row["request_id"] == r.request_id and row["user_id"] == "u1" and row["role"] == "employee"


# ------------------------------------------------------------------ secrets never reach the trace
SECRET = "hunter2hunter2"


def _assert_secret_nowhere(world, result):
    """The secret must not be in the user-visible trace, nor in ANY column of ANY audit row (trace_json included)."""
    assert SECRET not in json.dumps(result.trace)
    for row in world.audit_rows():
        for column, value in row.items():
            assert SECRET not in str(value), f"secret found in audit_log.{column}"


def test_a_password_typed_into_a_question_never_reaches_the_trace_or_the_audit_row(world_factory):
    llm = ScriptedLLM(classify=[classify()], grade_private=[grade()], generate_answer=[answer()], validate=[valid()])
    w = world_factory(llm)
    r = w.ask(f"How do I connect to the VPN? my password: {SECRET}")
    assert r.outcome == "answered"
    _assert_secret_nowhere(w, r)
    retrieve = next(e for e in r.trace if e["node"] == "private_retrieve")["summary"]
    assert "How do I connect to the VPN?" in retrieve["query"]              # redacted, not deleted
    assert "[REDACTED_SECRET]" in retrieve["query"]


def test_a_secret_echoed_back_by_the_llm_is_redacted_in_every_trace_field(world_factory):
    """The grader's `missing` and the rewriter's output are LLM text; if they repeat the secret it is still scrubbed."""
    llm = ScriptedLLM(classify=[classify()],
                      grade_private=[grade("insufficient", [f"vpn password: {SECRET}"])],
                      rewrite=[rewrite(f"vpn gateway password: {SECRET}")])
    w = world_factory(llm, max_rewrites=1)
    r = w.ask(f"vpn will not connect, my password: {SECRET}")
    assert r.outcome == "abstained"
    _assert_secret_nowhere(w, r)
    events = {e["node"]: e["summary"] for e in r.trace}
    assert "[REDACTED_SECRET]" in events["rewrite_query"]["new_query"]
    assert "[REDACTED_SECRET]" in " ".join(events["grade_private"]["missing"])


def test_the_secret_stays_out_of_the_trace_on_the_web_search_path_too(world_factory):
    llm = ScriptedLLM(classify=[classify("external_current")], grade_private=[grade("insufficient", ["teams outage"])])
    w = world_factory(llm)
    r = w.ask(f"Is Teams down? my login is jane and my password: {SECRET}")
    assert w.search.queries == []                                          # the sanitizer refused to send it
    _assert_secret_nowhere(w, r)


def test_event_scrubs_nested_strings_and_leaves_other_values_alone():
    import time

    from copilot.agents.nodes import _event

    e = _event("x", time.perf_counter(), query=f"my password: {SECRET}", flag=True, n=3, nothing=None,
               nested={"items": [f"api key = {SECRET}abc1", "plain text"], "pair": (f"secret: {SECRET}", 1.5)},
               evidence=[{"chunk_id": "doc_05579d053d5b4c36:v1:0002", "document": "vpn_connection_guide.txt"}])
    s = e["summary"]
    assert SECRET not in json.dumps(e)
    assert s["flag"] is True and s["n"] == 3 and s["nothing"] is None and s["nested"]["pair"][1] == 1.5
    assert s["nested"]["items"][1] == "plain text"
    assert s["evidence"] == [{"chunk_id": "doc_05579d053d5b4c36:v1:0002", "document": "vpn_connection_guide.txt"}]
    assert e["node"] == "x" and isinstance(e["duration_ms"], float)


def test_audit_query_text_can_be_reduced_to_a_hash(world_factory):
    llm = ScriptedLLM(classify=[classify("unrelated")])
    w = world_factory(llm, audit_store_query_text=False)
    w.ask("Who won the cricket match yesterday?")
    assert w.audit_rows()[0]["query_text"].startswith("sha256:")


def test_audit_query_text_is_redacted(world_factory):
    llm = ScriptedLLM(classify=[classify("unrelated")])
    w = world_factory(llm)
    w.ask("my password: hunter2hunter2 and who won the cricket match?")
    assert "hunter2hunter2" not in w.audit_rows()[0]["query_text"]


def test_invalid_inputs_are_rejected_before_any_work(world_factory):
    w = world_factory(ScriptedLLM())
    with pytest.raises(ValueError):
        w.ask("   ")
    with pytest.raises(ValueError):
        w.ask("question", role="superuser")
    assert w.retrieve_calls == 0
