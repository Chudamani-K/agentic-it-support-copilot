"""Builds the LangGraph StateGraph (docs/PHASE1_ARCHITECTURE.md §3).

Without a MemoryService the graph is exactly the Phase 4 one. With one, three nodes are added:
  START -> memory_command -> (command handled) audit_log | classify -> memory_retrieve -> private_retrieve ...
  ... validate_answer(passed) -> memory_write -> audit_log
The credential gate runs inside `classify`, before any memory is read.
"""
from __future__ import annotations

from functools import partial

from langgraph.graph import END, START, StateGraph

from copilot.agents import routing
from copilot.agents.nodes import AgentNodes
from copilot.agents.state import AgentState


def build_graph(nodes: AgentNodes):
    s = nodes.settings
    mem = nodes.memory is not None
    g = StateGraph(AgentState)
    names = ["classify", "refuse_credential", "private_retrieve", "grade_private", "rewrite_query",
             "external_search", "grade_external", "generate_answer", "validate_answer", "abstain", "audit_log"]
    if mem:
        names += ["memory_command", "memory_retrieve", "memory_write"]
    for name in names:
        g.add_node(name, getattr(nodes, name))
    if mem:
        g.add_edge(START, "memory_command")
        g.add_conditional_edges("memory_command", routing.after_memory_command, ["audit_log", "classify"])
        g.add_conditional_edges("classify", partial(routing.after_classify, memory=True),
                                ["refuse_credential", "abstain", "memory_retrieve"])
        g.add_conditional_edges("memory_retrieve", routing.after_memory_retrieve,
                                ["private_retrieve", "generate_answer", "abstain"])
        g.add_edge("memory_write", "audit_log")
        g.add_conditional_edges("generate_answer", routing.after_generate, ["validate_answer", "abstain"])
    else:
        g.add_edge("generate_answer", "validate_answer")
        g.add_edge(START, "classify")
        g.add_conditional_edges("classify", routing.after_classify,
                                ["refuse_credential", "abstain", "private_retrieve"])
    g.add_edge("refuse_credential", "audit_log")
    g.add_edge("private_retrieve", "grade_private")
    g.add_conditional_edges("grade_private", partial(routing.after_grade_private, max_rewrites=s.max_rewrites),
                            ["generate_answer", "rewrite_query", "external_search", "abstain"])
    g.add_edge("rewrite_query", "private_retrieve")
    g.add_conditional_edges("external_search", routing.after_external_search,
                            ["grade_external", "generate_answer", "abstain"])
    g.add_conditional_edges("grade_external", routing.after_grade_external, ["generate_answer", "abstain"])
    g.add_conditional_edges("validate_answer",
                            partial(routing.after_validate, max_corrections=s.max_corrections, memory=mem),
                            ["memory_write" if mem else "audit_log", "generate_answer", "abstain"])
    g.add_edge("abstain", "audit_log")
    g.add_edge("audit_log", END)
    return g.compile()
