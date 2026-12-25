"""Conditional edges: pure functions of the state, unit-tested without any LLM."""
from __future__ import annotations

from copilot.agents import gates
from copilot.agents.state import AgentState


def after_memory_command(state: AgentState) -> str:
    return "audit_log" if state.get("command_handled") else "classify"


def after_classify(state: AgentState, memory: bool = False) -> str:
    """With `memory=True` (the agent has a MemoryService) the remembered facts are loaded next, and a question about the
    user themself (`memory_query`) is answered from them alone. The credential route is checked first either way."""
    route = state["classification"]["route"]
    if route == "credential_request":
        return "refuse_credential"
    if memory:
        if state["classification"].get("memory_query"):
            return "memory_retrieve"
        return "abstain" if route == "unrelated" else "memory_retrieve"
    if route == "unrelated":
        return "abstain"
    return "private_retrieve"           # internal_it, sensitive (informational), both, external_current


def after_memory_retrieve(state: AgentState) -> str:
    if state["classification"].get("memory_query"):
        return "generate_answer" if state.get("memories") else "abstain"     # nothing saved: say so, do not guess
    return "private_retrieve"


def after_generate(state: AgentState) -> str:
    """Only used when memory is enabled. A memory-only answer that honestly says 'nothing saved' (and cites nothing) skips
    validation: its text was replaced by the fixed no_memory message, so there is nothing to verify."""
    return "abstain" if state.get("nothing_saved") else "validate_answer"


def after_grade_private(state: AgentState, max_rewrites: int) -> str:
    route = state["classification"]["route"]
    verdict = state.get("private_grade", {}).get("verdict", "insufficient")
    if verdict == "sufficient" and route not in ("external_current", "both"):
        return "generate_answer"
    if (verdict != "sufficient" and route in ("internal_it", "sensitive")
            and state.get("rewrite_count", 0) < max_rewrites):
        return "rewrite_query"           # bounded retry; outside-world questions go to the web instead of rewriting
    decision = gates.decide_external(route, state.get("private_grade"), state["original_query"])
    if decision.allowed:
        return "external_search"
    return "generate_answer" if verdict in ("sufficient", "partial") else "abstain"


def after_external_search(state: AgentState) -> str:
    if state.get("external_results"):
        return "grade_external"
    return _answer_or_abstain(state)


def after_grade_external(state: AgentState) -> str:
    return _answer_or_abstain(state, external_accepted=bool(state.get("external_grade", {}).get("accepted")))


def _answer_or_abstain(state: AgentState, external_accepted: bool = False) -> str:
    verdict = state.get("private_grade", {}).get("verdict", "insufficient")
    return "generate_answer" if (external_accepted or verdict in ("sufficient", "partial")) else "abstain"


def after_validate(state: AgentState, max_corrections: int, memory: bool = False) -> str:
    if state.get("validation", {}).get("passed"):
        return "memory_write" if memory else "audit_log"       # memory is written only after a validated answer
    if state.get("correction_count", 0) <= max_corrections:
        return "generate_answer"         # one correction pass with the validator's issues
    return "abstain"
