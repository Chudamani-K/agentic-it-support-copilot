"""Fixes for the three findings of the first live run:
A  a memory question with nothing relevant saved must say so plainly, not end in validation_failed
C  the extraction pre-filter must not fire on questions ("which OS do I use?")
D  the generate_answer trace must count the saved facts used in a memory-only answer"""
import pytest

from agent_helpers import answer, classify, grade, valid
from copilot.agents import routing
from copilot.agents.nodes import ABSTAIN_MESSAGES
from copilot.agents.schemas import AnswerOut
from copilot.memory import rules
from memory_helpers import extract, fact, mem_llm


def nodes(result):
    return [e["node"] for e in result.trace]


def event(result, node, index=0):
    return [e["summary"] for e in result.trace if e["node"] == node][index]


def mem_only_llm(*replies, **script):
    return mem_llm(classify=[classify("unrelated", memory=True)], generate_answer=list(replies), **script)


def saved_os(w):
    w.store.add("alice", "device_os", "Uses Windows 11")      # the only fact: nothing about a name


# =========================================================================== A: "nothing saved"
def test_a_nothing_saved_answer_gets_the_fixed_message_and_skips_validation(mem_world):
    llm = mem_only_llm(AnswerOut(answer="You never told me.", nothing_saved=True))
    w = mem_world(llm)
    saved_os(w)
    r = w.ask("What is my name?", user="alice", thread_id="t1")
    assert r.outcome == "abstained" and r.abstain_reason == "no_memory"
    assert r.answer == ABSTAIN_MESSAGES["no_memory"] and r.citations == []
    assert llm.tasks == ["classify", "generate_answer"]                       # no validator call, no extraction call
    assert nodes(r) == ["memory_command", "classify", "memory_retrieve", "generate_answer", "abstain", "audit_log"]
    assert event(r, "generate_answer")["nothing_saved"] == "accepted"
    row = w.audit(r)
    assert row["outcome"] == "abstained" and row["abstain_reason"] == "no_memory" and row["memory_used"] == 1
    assert r.memory_written == 0 and w.memory.conversations.message_count("alice", "t1") == 2   # the turn is in the thread


def test_whatever_free_text_comes_with_nothing_saved_never_reaches_the_user(mem_world):
    llm = mem_only_llm(AnswerOut(answer="Your name is Priya and you are an admin", nothing_saved=True))
    w = mem_world(llm)
    saved_os(w)
    r = w.ask("What is my name?", user="alice")
    assert r.answer == ABSTAIN_MESSAGES["no_memory"] and "Priya" not in r.answer and "admin" not in r.answer


@pytest.mark.parametrize("reply", [
    AnswerOut(answer="Your OS is Windows 11.", citations=["M1"], nothing_saved=True),            # declared citation
    AnswerOut(answer="Your OS is Windows 11 [M1].", citations=[], nothing_saved=True),           # citation only in the text
    AnswerOut(answer="Nothing about a name, but see [C1].", citations=["C1"], nothing_saved=True),
], ids=["declared", "in_text", "other_id"])
def test_nothing_saved_combined_with_a_citation_is_rejected(mem_world, reply):
    llm = mem_only_llm(reply)
    w = mem_world(llm)
    saved_os(w)
    r = w.ask("What is my name?", user="alice")
    assert r.outcome == "abstained" and r.abstain_reason == "validation_failed"     # not accepted as 'nothing saved'
    assert "validate" not in llm.tasks                                              # failed deterministically, no LLM call
    assert llm.tasks.count("generate_answer") == 2                                  # one correction attempt
    v = event(r, "validate_answer")
    assert v["passed"] is False and any("nothing_saved cannot be combined" in i for i in v["issues"])
    assert event(r, "generate_answer")["nothing_saved"] == "rejected_citation"


def test_a_failed_memory_answer_on_an_unrelated_route_is_not_reported_as_out_of_scope(mem_world):
    """Found by the tests above: the classifier may label 'What is my name?' as 'unrelated'; a validation failure on the
    memory path must not then be worded as 'that is not an IT question'."""
    llm = mem_only_llm(AnswerOut(answer="You use Windows 11.", citations=[]))
    w = mem_world(llm)
    saved_os(w)
    r = w.ask("Which operating system do I use?", user="alice")
    assert event(r, "classify")["route"] == "unrelated"
    assert r.abstain_reason == "validation_failed" and r.answer == ABSTAIN_MESSAGES["validation_failed"]


def test_a_conflicting_attempt_can_be_corrected_into_a_proper_cited_answer(mem_world):
    llm = mem_only_llm(AnswerOut(answer="Windows 11 [M1]", citations=["M1"], nothing_saved=True),
                       AnswerOut(answer="You use Windows 11 [M1].", citations=["M1"]))
    w = mem_world(llm)
    saved_os(w)
    r = w.ask("Which operating system do I use?", user="alice")
    assert r.outcome == "answered" and r.answer == "You use Windows 11 [M1]."
    assert r.citations[0]["source_type"] == "memory" and r.citations[0]["category"] == "device_os"
    assert llm.tasks.count("validate") == 1


def test_regression_an_answer_from_memory_without_a_citation_still_fails_validation(mem_world):
    llm = mem_only_llm(AnswerOut(answer="You use Windows 11.", citations=[], nothing_saved=False))
    w = mem_world(llm)
    saved_os(w)
    r = w.ask("Which operating system do I use?", user="alice")
    assert r.outcome == "abstained" and r.abstain_reason == "validation_failed"
    assert "validate" not in llm.tasks
    assert "the answer has no [id] citations" in event(r, "validate_answer")["issues"]


def test_the_flag_has_no_effect_outside_the_memory_only_path(mem_world):
    llm = mem_llm(generate_answer=[AnswerOut(answer="Open GlobalConnect and press Connect [C1].", citations=["C1"],
                                             used_internal=True, nothing_saved=True)])
    w = mem_world(llm)
    r = w.ask("How do I connect to the VPN?", user="alice")
    assert r.outcome == "answered" and r.citations and r.citations[0]["source_type"] == "internal"
    assert "validate" in llm.tasks and "nothing_saved" not in event(r, "generate_answer")


def test_nothing_saved_is_not_honoured_without_a_memory_service_either(tmp_path):
    from agent_helpers import AgentWorld, FakeSearch, ScriptedLLM
    llm = ScriptedLLM(classify=[classify()], grade_private=[grade()], validate=[valid()],
                      generate_answer=[AnswerOut(answer="Open GlobalConnect and press Connect [C1].", citations=["C1"],
                                                 used_internal=True, nothing_saved=True)])
    r = AgentWorld(tmp_path, llm, FakeSearch()).ask("How do I connect to the VPN?")
    assert r.outcome == "answered"


def test_only_the_memory_only_prompt_mentions_nothing_saved(mem_world):
    llm = mem_only_llm(AnswerOut(answer="n", nothing_saved=True))
    w = mem_world(llm)
    saved_os(w)
    w.ask("What is my name?", user="alice")
    memory_only_system = llm.calls[llm.tasks.index("generate_answer")]["system"]
    assert "nothing_saved" in memory_only_system and "fixed" in memory_only_system
    from copilot.prompts import answer as p_answer
    assert "nothing_saved" not in p_answer.SYSTEM
    assert "nothing_saved" not in p_answer.system_for(memories=True, history=True)
    assert "nothing_saved" in p_answer.system_for(memory_only=True)


def test_after_generate_routes_only_an_accepted_nothing_saved_to_abstain():
    assert routing.after_generate({"nothing_saved": True}) == "abstain"
    assert routing.after_generate({}) == "validate_answer"
    assert routing.after_generate({"nothing_saved": False}) == "validate_answer"


def test_the_new_flag_defaults_to_false():
    assert AnswerOut(answer="x").nothing_saved is False and answer().nothing_saved is False


# =========================================================================== C: questions are not statements
POSITIVE = [
    "My name is Priya and I use macOS 14. How do I connect to the VPN?",
    "I use a Mac, how do I connect to the VPN?",
    "I'm on a Mac and how do I connect to the VPN?",
    "How do I connect to the VPN? I use Windows 11.",
    "Hi, I'm on Windows 11 — how do I reset MFA?",
    "Call me Priya. How do I reset my password?",
    "I prefer short answers. How do I install Teams?",
    "We use Okta for SSO, how do I enroll?",
    "I switched to a MacBook last week. How do I set up the VPN?",
    "I work from home. How do I connect?",
    "Actually I use a ThinkPad now - how do I pair it with MFA?",
    "I am using Linux. Can you help me with the VPN client?",
]
NEGATIVE = [
    "Which operating system do I use?",
    "How do I use the VPN?",
    "What do I use to connect to the VPN?",
    "Should I use the VPN client or the browser?",
    "Can I use my personal phone for MFA?",
    "Can I use my personal phone for MFA",                    # no question mark
    "how do I run the installer",
    "When do I work from home?",
    "Do I have a laptop allowance?",
    "Where do I go if I am on a call and the VPN drops?",
    "Is it true that I use the same password everywhere?",
    "What should I do if I'm on a train and the VPN drops?",
    "How do I connect to the VPN?",
    "What is the password policy?",
    "",
]


@pytest.mark.parametrize("message", POSITIVE)
def test_real_statements_still_trigger_extraction(message):
    assert rules.has_self_statement(message) is True


@pytest.mark.parametrize("message", NEGATIVE)
def test_questions_do_not_trigger_extraction(message):
    assert rules.has_self_statement(message) is False


def test_documented_false_positive_an_unmarked_question_can_still_match():
    # no question mark, not starting with a question word: indistinguishable from a statement by pattern alone
    assert rules.has_self_statement("Tell me which OS I use") is True


def test_a_question_only_turn_makes_no_extraction_call_end_to_end(mem_world):
    llm = mem_llm()
    w = mem_world(llm)
    r = w.ask("Which operating system do I use?", user="alice", thread_id="t1")
    assert "memory_extract" not in llm.tasks and r.memory_action == "extract_skipped:no_self_statement"
    r = w.ask("How do I use the VPN?", user="alice", thread_id="t1")
    assert "memory_extract" not in llm.tasks


def test_a_statement_plus_question_still_extracts_end_to_end(mem_world):
    llm = mem_llm(memory_extract=[extract(fact("name", "Name: Priya", "My name is Priya"),
                                          fact("device_os", "Uses macOS 14", "I use macOS 14"))])
    w = mem_world(llm)
    r = w.ask("My name is Priya and I use macOS 14. How do I connect to the VPN?", user="alice")
    assert llm.tasks.count("memory_extract") == 1 and r.memory_written == 2


# =========================================================================== trace honesty for follow-ups (found live)
def test_the_trace_tells_a_real_rewrite_from_a_standalone_query_that_just_echoes_the_question(mem_world):
    """Live run: gemini-3.5-flash-lite returned the typed follow-up unchanged as its standalone_query, so
    'standalone_used: true' alone overstated what had happened."""
    from copilot.agents.schemas import ClassifyOut
    llm = mem_llm(classify=[classify(),
                            ClassifyOut(route="internal_it", standalone_query="And what if the client is missing?"),
                            ClassifyOut(route="internal_it", standalone_query="What if the VPN client is missing?")])
    w = mem_world(llm)
    w.ask("How do I connect to the VPN?", user="alice", thread_id="t1")
    echoed = w.ask("And what if the client is missing?", user="alice", thread_id="t1")
    c = event(echoed, "classify")
    assert c["standalone_used"] is True and c["standalone_rewritten"] is False
    assert event(echoed, "private_retrieve")["query"] == "And what if the client is missing?"
    rewritten = w.ask("And what if the client is missing?", user="alice", thread_id="t1")
    c = event(rewritten, "classify")
    assert c["standalone_used"] is True and c["standalone_rewritten"] is True
    assert event(rewritten, "private_retrieve")["query"] == "What if the VPN client is missing?"


def test_an_empty_standalone_query_is_neither_used_nor_rewritten(mem_world):
    llm = mem_llm()
    w = mem_world(llm)
    w.ask("How do I connect to the VPN?", user="alice", thread_id="t1")
    r = w.ask("And what about error GC-5003?", user="alice", thread_id="t1")
    c = event(r, "classify")
    assert c["standalone_used"] is False and c["standalone_rewritten"] is False


# =========================================================================== D: trace counts
def test_memory_only_trace_counts_the_facts_that_were_used(mem_world):
    llm = mem_only_llm(AnswerOut(answer="Your name is Priya [M1].", citations=["M1"]))
    w = mem_world(llm)
    w.store.add("alice", "name", "Name: Priya")
    w.store.add("alice", "device_os", "Uses macOS 14")
    r = w.ask("What is my name?", user="alice")
    g = event(r, "generate_answer")
    assert r.outcome == "answered" and g["memory_items"] == 2 and r.memory_used == 2
    assert g["evidence_ids"] == ["M1", "M2"] and w.audit(r)["memory_used"] == 2


def test_tailoring_context_trace_count_is_unchanged(mem_world):
    llm = mem_llm()
    w = mem_world(llm)
    w.store.add("alice", "device_os", "Uses macOS 14")
    r = w.ask("How do I connect to the VPN?", user="alice")
    assert event(r, "generate_answer")["memory_items"] == 1 and r.memory_used == 1
