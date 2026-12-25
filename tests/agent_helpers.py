"""Test doubles for the agent. These exercise CONTROL FLOW (routing, gates, retries, audit), not answer quality:
the 'LLM' replies with whatever the test scripts. Answer quality is only ever judged with the real model
(tests/live, scripts/ and the evaluation framework)."""
from __future__ import annotations

from collections import defaultdict

from copilot.agents.agent import CopilotAgent
from copilot.agents.schemas import (AnswerOut, ClassifyOut, ExternalGradeOut, ExternalItemGrade, GradeOut, RewriteOut,
                                    SupportedPoint, ValidateOut)
from copilot.llm.gemini import StructuredResult, Usage
from copilot.retrieval.retriever import HybridRetriever
from copilot.tools.tavily import SearchError, WebResult
from envs import Env
from rhelpers import FakeReranker, load


class ScriptedLLM:
    """Returns queued objects per task, records every prompt, and fails loudly if an unscripted call is made."""

    def __init__(self, **script):
        self.queues = {task: list(items) for task, items in script.items()}
        self.calls: list[dict] = []

    def add(self, task, *items):
        self.queues.setdefault(task, []).extend(items)
        return self

    def generate_structured(self, *, task, system, user, schema, temperature=0.0):
        self.calls.append({"task": task, "system": system, "user": user})
        queue = self.queues.get(task)
        if not queue:
            raise AssertionError(f"unexpected LLM call for task {task!r}")
        item = queue.pop(0) if len(queue) > 1 else queue[0]       # the last scripted reply repeats
        if isinstance(item, Exception):
            raise item
        assert isinstance(item, schema), (task, type(item), schema)
        return StructuredResult(item, Usage(100, 20), f"scripted-{task}")

    @property
    def tasks(self):
        return [c["task"] for c in self.calls]

    def prompts(self, task):
        return [c["user"] for c in self.calls if c["task"] == task]


class FakeSearch:
    def __init__(self, results=None, error=None):
        self.results = results if results is not None else [
            WebResult("https://learn.microsoft.com/status", "Microsoft 365 status", "No incidents reported for Teams today.",
                      "learn.microsoft.com", "2026-12-09", True)]
        self.error = error
        self.queries: list[str] = []

    def search(self, query):
        self.queries.append(query)
        if self.error:
            raise self.error
        return list(self.results)


class SpyRetriever(HybridRetriever):
    calls = 0

    def retrieve(self, *a, **kw):
        type(self).calls += 1
        self.calls_here = getattr(self, "calls_here", 0) + 1
        return super().retrieve(*a, **kw)


# canned structured replies
def classify(route="internal_it", memory=False):
    return ClassifyOut(route=route, memory_query=memory, reason="scripted")


def grade(verdict="sufficient", missing=(), public=False, company=False, ids=("C1",)):
    return GradeOut(verdict=verdict, supported=[SupportedPoint(point="p", chunk_ids=list(ids))] if verdict != "insufficient" else [],
                    missing=list(missing), missing_is_public_product_knowledge=public, company_specific_policy=company)


def answer(text="Open GlobalConnect and press Connect [C1].", cites=("C1",), internal=True, external=False):
    return AnswerOut(answer=text, citations=list(cites), used_internal=internal, used_external=external)


def valid(passed=True, issues=()):
    return ValidateOut(passed=passed, issues=list(issues))


def ext_grade(*accepted_ids, all_ids=("W1",)):
    return ExternalGradeOut(results=[ExternalItemGrade(id=i, accept=i in accepted_ids, reason="scripted") for i in all_ids])


def rewrite(q="vpn gateway unreachable GC-5003"):
    return RewriteOut(query=q)


class AgentWorld:
    def __init__(self, tmp_path, llm: ScriptedLLM, search=None, **overrides):
        self.env = Env(tmp_path, **overrides)
        self.doc_ids = load(self.env)
        self.llm, self.search = llm, search
        self.retriever = HybridRetriever(self.env.conn, self.env.embedder, self.env.store, self.env.settings, FakeReranker())
        self.retrieve_calls = 0
        original = self.retriever.retrieve

        def counted(*a, **kw):
            self.retrieve_calls += 1
            return original(*a, **kw)

        self.retriever.retrieve = counted
        self.agent = CopilotAgent(self.env.conn, self.retriever, llm, search, self.env.settings)

    def ask(self, question, role="employee", department="it", user="u1", **kw):
        return self.agent.ask(question, user_id=user, role=role, department=department, **kw)

    def audit_rows(self):
        return [dict(r) for r in self.env.conn.execute("SELECT * FROM audit_log ORDER BY created_at")]
