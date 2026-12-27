"""The memory edges of the graph are pure functions of the state, like the other routing functions."""
import pytest

from copilot.agents import routing


def cls(route, memory_query=False):
    return {"classification": {"route": route, "memory_query": memory_query}}


def test_after_memory_command():
    assert routing.after_memory_command({"command_handled": True}) == "audit_log"
    assert routing.after_memory_command({"command_handled": False}) == "classify"
    assert routing.after_memory_command({}) == "classify"


@pytest.mark.parametrize("route, memory_query, expected", [
    ("credential_request", False, "refuse_credential"),
    ("credential_request", True, "refuse_credential"),          # the gate always wins, whatever the flag says
    ("unrelated", False, "abstain"),
    ("unrelated", True, "memory_retrieve"),                      # "what is my name?" is not an IT question but is answerable
    ("internal_it", False, "memory_retrieve"),
    ("external_current", False, "memory_retrieve"),
    ("both", True, "memory_retrieve"),
    ("sensitive", False, "memory_retrieve"),
])
def test_after_classify_with_memory(route, memory_query, expected):
    assert routing.after_classify(cls(route, memory_query), memory=True) == expected


@pytest.mark.parametrize("route, expected", [
    ("credential_request", "refuse_credential"), ("unrelated", "abstain"), ("internal_it", "private_retrieve"),
])
def test_after_classify_without_memory_is_unchanged(route, expected):
    assert routing.after_classify(cls(route, True)) == expected


def test_after_memory_retrieve():
    assert routing.after_memory_retrieve({**cls("internal_it"), "memories": [{"id": "M1"}]}) == "private_retrieve"
    assert routing.after_memory_retrieve({**cls("internal_it"), "memories": []}) == "private_retrieve"
    assert routing.after_memory_retrieve({**cls("unrelated", True), "memories": [{"id": "M1"}]}) == "generate_answer"
    assert routing.after_memory_retrieve({**cls("unrelated", True), "memories": []}) == "abstain"


def test_memory_is_written_only_after_a_validated_answer():
    passed = {"validation": {"passed": True}}
    assert routing.after_validate(passed, 1, memory=True) == "memory_write"
    assert routing.after_validate(passed, 1) == "audit_log"
    failed = {"validation": {"passed": False}, "correction_count": 1}
    assert routing.after_validate(failed, 1, memory=True) == "generate_answer"
    assert routing.after_validate({**failed, "correction_count": 2}, 1, memory=True) == "abstain"
