"""The LangGraph agent: state, deterministic gates, nodes, routing and the compiled graph.

schemas.py   structured outputs the LLM must produce (Pydantic)
state.py     the graph state
gates.py     deterministic policy code: credential gate, external-search gate, output scan, citation check
nodes.py     one method per graph node (LLM calls, retrieval, search, audit)
routing.py   conditional-edge functions (pure, unit-tested)
build.py     builds the StateGraph
agent.py     CopilotAgent.ask(): the entry point used by the API and the evaluation
"""
