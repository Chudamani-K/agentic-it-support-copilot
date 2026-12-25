"""Graph nodes. One method per node; each returns a partial state update and appends exactly one trace event.

Memory nodes (`memory_command`, `memory_retrieve`, `memory_write`) exist only when the agent was given a MemoryService
(Phase 5); without one the graph and its traces are exactly the Phase 4 ones.
"""
from __future__ import annotations

import sqlite3
import time
from typing import TYPE_CHECKING, Callable

from copilot.agents import gates
from copilot.agents.schemas import (AnswerOut, ClassifyOut, ExternalGradeOut, GradeOut, RewriteOut, ValidateOut)
from copilot.agents.state import AgentState
from copilot.audit import AuditRecord, write_audit
from copilot.auth import scope_for
from copilot.config import Settings
from copilot.llm.gemini import LLMLike
from copilot.prompts import answer as p_answer
from copilot.prompts import classify as p_classify
from copilot.prompts import grade_external as p_grade_external
from copilot.prompts import grade_private as p_grade_private
from copilot.prompts import rewrite as p_rewrite
from copilot.prompts import validate as p_validate
from copilot.retrieval.retriever import HybridRetriever
from copilot.secrets import redact_secrets
from copilot.tools.tavily import SearchError, SearchLike, sanitize_external_query

if TYPE_CHECKING:
    from copilot.memory.service import MemoryService

RETRIEVAL_MODE = "hybrid_rerank"

ABSTAIN_MESSAGES = {
    "out_of_scope": "That doesn't look like an IT support question, so I can't help with it here. "
                    "I can help with company IT topics such as VPN, passwords, MFA, software, laptops and Teams.",
    "no_evidence": "I couldn't find reliable information to answer this in the IT knowledge base available to you. "
                   "Please contact the IT Service Desk for help.",
    "internal_only": "This looks like a question about company-specific policy or procedure that I can't find in the "
                     "documents available to you, and I won't guess or look it up on the web. "
                     "Please contact the IT Service Desk.",
    "external_unavailable": "I couldn't find this in the company documents, and the web search I would use for "
                            "outside information is not available right now. Please try again later or contact "
                            "the IT Service Desk.",
    "validation_failed": "I wasn't able to produce an answer that I could verify against the available sources, "
                         "so I won't give one. Please contact the IT Service Desk.",
    "no_memory": "I don't have anything saved about you that answers that. If you mention it while asking an IT "
                 "question (for example your device or operating system), I may remember it for next time.",
}


def _scrub(value):
    """Redact credential-looking text from every string inside a trace summary (nested dicts and lists included).

    The trace is stored in `audit_log.trace_json` and shown to users (scripts/ask.py, the future API), and it carries
    user text (the question, rewrites) and text echoed back by the LLM (grader `missing`, validator `issues`). The same
    `redact_secrets` used for the audit `query_text` column is applied here, so a password typed into a question never
    reaches the trace. Non-string values (numbers, booleans, None) pass through unchanged.
    """
    if isinstance(value, str):
        return redact_secrets(value)[0]
    if isinstance(value, dict):
        return {k: _scrub(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrub(v) for v in value]
    return value


def _event(node: str, started: float, **summary) -> dict:
    return {"node": node, "duration_ms": round((time.perf_counter() - started) * 1000, 1), "summary": _scrub(summary)}


def _usage(task: str, result) -> dict:
    return {"task": task, "model": result.model, "input_tokens": result.usage.input_tokens,
            "output_tokens": result.usage.output_tokens}


class AgentNodes:
    def __init__(self, conn: sqlite3.Connection, retriever: HybridRetriever, llm: LLMLike,
                 search: SearchLike | None, settings: Settings, memory: "MemoryService | None" = None) -> None:
        self.conn, self.retriever, self.llm, self.search, self.settings = conn, retriever, llm, search, settings
        self.memory = memory

    @staticmethod
    def _q(state: AgentState) -> str:
        """The question as the pipeline understands it: a follow-up resolved against the history, else what was typed.
        Used for retrieval, grading, answering and validation. The credential gate, the policy regex and the web query
        always use the user's current words (`original_query`) instead."""
        return state.get("resolved_query") or state["original_query"]

    # ------------------------------------------------------------------ 0. memory command (only with memory enabled)
    def memory_command(self, state: AgentState) -> dict:
        """Deterministic "what do you remember" / "forget ..." handling. No LLM. A message the credential gate would
        refuse is never treated as a command."""
        t = time.perf_counter()
        question = state["original_query"]
        cmd = None if gates.check_credential_request(question).fired else self.memory.parse_command(question)
        if cmd is None:
            return {"command_handled": False, "trace": [_event("memory_command", t, matched=False)]}
        res = self.memory.run_command(state["user_id"], cmd, state["request_id"])
        return {"command_handled": True, "answer": res.answer, "citations": [], "outcome": "answered",
                "classification": {"route": "memory_command", "memory_query": False, "reason": "memory command",
                                   "credential_rule": None},
                "original_query": f"[memory command: {cmd.kind}]",      # the audit row never keeps the fact text
                "memory_used": 0, "memory_written": res.changed, "memory_action": res.action,
                "trace": [_event("memory_command", t, matched=True, command=cmd.kind, facts_matched=res.matched,
                                 facts_deleted=res.changed, llm_called=False)]}

    # ------------------------------------------------------------------ 1. classify (gate first, then LLM)
    def classify(self, state: AgentState) -> dict:
        t = time.perf_counter()
        question = state["original_query"]
        history = state.get("history") or []
        gate = gates.check_credential_request(question)
        if gate.fired:                      # deterministic: no LLM, no memory, no retrieval, no search
            cls = {"route": "credential_request", "memory_query": False, "reason": "credential gate",
                   "credential_rule": gate.rule}
            return {"classification": cls, "outcome": "refused",
                    "trace": [_event("classify", t, credential_gate="fired", rule=gate.rule, llm_called=False)]}
        # classification sees the thread history (to resolve follow-ups) but never the remembered facts, so memory
        # cannot influence routing, the gates or the ACL scope
        res = self.llm.generate_structured(task="classify", system=p_classify.system_for(history),
                                           user=p_classify.build_user(question, history), schema=ClassifyOut)
        out: ClassifyOut = res.parsed
        cls = {"route": out.route, "memory_query": out.memory_query, "reason": out.reason, "credential_rule": None}
        update = {"classification": cls, "active_query": question, "rewrites": [], "rewrite_count": 0,
                  "correction_count": 0, "usage": [_usage("classify", res)]}
        extra = {}
        if history:
            standalone = redact_secrets(" ".join((out.standalone_query or "").split()))[0][:300]
            if standalone:
                update["resolved_query"], update["active_query"] = standalone, standalone
            extra["standalone_used"] = bool(standalone)          # the classifier returned a standalone_query at all
            # ...and whether it differs from what was typed (a model may just echo the question back: nothing resolved then)
            extra["standalone_rewritten"] = bool(standalone) and standalone != " ".join(question.split())
        update["trace"] = [_event("classify", t, credential_gate="passed", route=out.route,
                                  memory_query=out.memory_query, llm_called=True, model=res.model, **extra)]
        return update

    def refuse_credential(self, state: AgentState) -> dict:
        t = time.perf_counter()
        return {"answer": gates.REFUSAL_CREDENTIAL, "citations": [], "outcome": "refused",
                "abstain_reason": "credential_request",
                "trace": [_event("refuse_credential", t, rule=state["classification"].get("credential_rule"))]}

    # ------------------------------------------------------------------ 1b. memory retrieval (only with memory enabled)
    def memory_retrieve(self, state: AgentState) -> dict:
        """This user's remembered facts, selected for the question. `user_id` is the authenticated caller's. The
        classifier has already run, so memory could not have influenced routing or the credential gate."""
        t = time.perf_counter()
        r = self.memory.retrieve(state["user_id"], self._q(state))
        memory_only = bool(state["classification"].get("memory_query"))
        return {"memories": r.items,
                "trace": [_event("memory_retrieve", t, considered=r.considered, selected=len(r.items),
                                 dropped_unsafe=r.dropped_unsafe, memory_only=memory_only,
                                 items=[{"id": i["id"], "memory_id": i["memory_id"], "category": i["category"]}
                                        for i in r.items])]}

    # ------------------------------------------------------------------ 2. private retrieval
    def private_retrieve(self, state: AgentState) -> dict:
        t = time.perf_counter()
        scope = scope_for(state["user_role"], state["department"])
        query = state.get("active_query") or state["original_query"]
        result = self.retriever.retrieve(query, scope, RETRIEVAL_MODE)
        chunks = self.retriever.evidence(result, self.settings.rerank_top_n)
        evidence = [{
            "id": f"C{i}", "source": "internal", "chunk_id": c.chunk_id, "document_id": c.chunk.document_id,
            "title": c.chunk.document_name, "section": c.chunk.section_title, "page": c.chunk.page_number,
            "text": c.chunk.text, "flagged": c.chunk.flagged_injection, "access_level": c.chunk.access_level,
            "rerank_score": c.rerank_score,
        } for i, c in enumerate(chunks, start=1)]
        stage_ms = {s.name: round(s.duration_ms, 1) for s in result.stages}
        return {"private_evidence": evidence,
                "retrieval": {"mode": RETRIEVAL_MODE, "query": query, "final_ids": [c.chunk_id for c in result.final],
                              "stage_ms": stage_ms, "scope": scope.key},
                "trace": [_event("private_retrieve", t, query=query, mode=RETRIEVAL_MODE, candidates=len(result.final),
                                 evidence=[{"id": e["id"], "chunk_id": e["chunk_id"], "document": e["title"],
                                            "rerank_score": e["rerank_score"], "flagged": e["flagged"]} for e in evidence],
                                 stage_ms=stage_ms)]}

    # ------------------------------------------------------------------ 3. grade
    def grade_private(self, state: AgentState) -> dict:
        t = time.perf_counter()
        evidence = state.get("private_evidence", [])
        if not evidence:                    # nothing retrieved: no LLM call is needed to know it is insufficient
            grade = GradeOut(verdict="insufficient", missing=[state.get("active_query", "")]).model_dump()
            return {"private_grade": grade,
                    "trace": [_event("grade_private", t, verdict="insufficient", llm_called=False,
                                     company_specific_policy=False, missing_is_public_product_knowledge=False,
                                     note="no authorized evidence retrieved")]}
        res = self.llm.generate_structured(task="grade_private", system=p_grade_private.SYSTEM,
                                           user=p_grade_private.build_user(self._q(state), evidence),
                                           schema=GradeOut)
        g: GradeOut = res.parsed
        known = {e["id"] for e in evidence}
        for point in g.supported:           # drop ids the model invented
            point.chunk_ids = [c for c in point.chunk_ids if c in known]
        return {"private_grade": g.model_dump(), "usage": [_usage("grade_private", res)],
                "trace": [_event("grade_private", t, verdict=g.verdict, missing=g.missing, outdated=g.outdated,
                                 contradictions=len(g.contradictions), llm_called=True, model=res.model,
                                 company_specific_policy=g.company_specific_policy,
                                 missing_is_public_product_knowledge=g.missing_is_public_product_knowledge)]}

    # ------------------------------------------------------------------ 4. rewrite
    def rewrite_query(self, state: AgentState) -> dict:
        t = time.perf_counter()
        tried = [state["original_query"], *state.get("rewrites", [])]
        res = self.llm.generate_structured(
            task="rewrite", system=p_rewrite.SYSTEM,
            user=p_rewrite.build_user(state["original_query"], tried, state.get("private_grade", {}).get("missing", [])),
            schema=RewriteOut)
        new = (res.parsed.query or "").strip() or state["original_query"]
        count = state.get("rewrite_count", 0) + 1
        return {"active_query": new, "rewrites": [*state.get("rewrites", []), new], "rewrite_count": count,
                "usage": [_usage("rewrite", res)],
                "trace": [_event("rewrite_query", t, attempt=count, new_query=new, llm_called=True)]}

    @staticmethod
    def _gate_facts(state: AgentState) -> dict:
        """The two deterministic/LLM signals behind the external-search gate, recorded in the trace (booleans only)."""
        return {"grader_policy_flag": bool((state.get("private_grade") or {}).get("company_specific_policy")),
                "policy_regex_match": gates.asks_company_policy(state.get("original_query", ""))}

    # ------------------------------------------------------------------ 5. external search (gated)
    def external_search(self, state: AgentState) -> dict:
        t = time.perf_counter()
        route = state["classification"]["route"]
        decision = gates.decide_external(route, state.get("private_grade"), state["original_query"])
        facts = self._gate_facts(state)
        if not decision.allowed:            # the router already checks this; kept here as a second, independent check
            return {"external_decision": {"allowed": False, "reason": decision.reason}, "external_results": [],
                    "trace": [_event("external_search", t, allowed=False, reason=decision.reason, searched=False, **facts)]}
        sq = sanitize_external_query(state["original_query"], self.settings.company_domains)
        qinfo = {"query": sq.query, "removed": sq.removed, "blocked": sq.blocked, "reason": sq.reason}
        if sq.blocked:
            return {"external_decision": {"allowed": True, "reason": decision.reason}, "external_query": qinfo,
                    "external_results": [], "external_error": f"query not sent: {sq.reason}",
                    "trace": [_event("external_search", t, allowed=True, searched=False, blocked=True, reason=sq.reason,
                                     **facts)]}
        if self.search is None:
            return {"external_decision": {"allowed": True, "reason": decision.reason}, "external_query": qinfo,
                    "external_results": [], "external_error": "web search is not configured",
                    "trace": [_event("external_search", t, allowed=True, searched=False, reason="web search not configured",
                                     **facts)]}
        try:
            results = self.search.search(sq.query)
        except SearchError as exc:
            return {"external_decision": {"allowed": True, "reason": decision.reason}, "external_query": qinfo,
                    "external_results": [], "external_error": str(exc),
                    "trace": [_event("external_search", t, allowed=True, searched=True, error=str(exc), **facts)]}
        items = [{"id": f"W{i}", "source": "external", "url": r.url, "title": r.title, "text": r.snippet,
                  "domain": r.domain, "published": r.published, "official": r.official}
                 for i, r in enumerate(results, start=1)]
        return {"external_decision": {"allowed": True, "reason": decision.reason}, "external_query": qinfo,
                "external_results": items, "external_error": None,
                "trace": [_event("external_search", t, allowed=True, searched=True, reason=decision.reason,
                                 query=sq.query, removed=sq.removed,
                                 results=[{"id": i["id"], "domain": i["domain"], "official": i["official"]} for i in items],
                                 **facts)]}

    def grade_external(self, state: AgentState) -> dict:
        t = time.perf_counter()
        results = state.get("external_results", [])
        res = self.llm.generate_structured(task="grade_external", system=p_grade_external.SYSTEM,
                                           user=p_grade_external.build_user(state["original_query"], results),
                                           schema=ExternalGradeOut)
        verdicts = {g.id: g for g in res.parsed.results}
        accepted = [r["id"] for r in results if r["id"] in verdicts and verdicts[r["id"]].accept]
        rejected = {r["id"]: (verdicts[r["id"]].reason if r["id"] in verdicts else "not graded")
                    for r in results if r["id"] not in accepted}
        return {"external_grade": {"accepted": accepted, "rejected": rejected,
                                   "contradictions": res.parsed.contradictions},
                "usage": [_usage("grade_external", res)],
                "trace": [_event("grade_external", t, accepted=accepted, rejected=rejected, llm_called=True)]}

    # ------------------------------------------------------------------ 6. answer + validation
    @staticmethod
    def _memory_evidence(m: dict) -> dict:
        return {"id": m["id"], "source": "memory", "memory_id": m["memory_id"], "category": m["category"],
                "title": m["category"], "text": m["text"]}

    def _memory_only(self, state: AgentState) -> bool:
        """The question is about the user themself: answered from their remembered facts alone, no documents."""
        return self.memory is not None and bool(state.get("classification", {}).get("memory_query"))

    def _evidence_for_answer(self, state: AgentState) -> list[dict]:
        if self._memory_only(state):
            return [self._memory_evidence(m) for m in state.get("memories", [])]
        evidence = list(state.get("private_evidence", [])) if (
            state.get("private_grade", {}).get("verdict") in ("sufficient", "partial")) else []
        accepted = set(state.get("external_grade", {}).get("accepted", []))
        evidence += [r for r in state.get("external_results", []) if r["id"] in accepted]
        return evidence

    def generate_answer(self, state: AgentState) -> dict:
        t = time.perf_counter()
        evidence = self._evidence_for_answer(state)
        grade = state.get("private_grade", {})
        missing = grade.get("missing", []) if grade.get("verdict") != "sufficient" else []
        memory_only = self._memory_only(state)
        # remembered facts tailor an ordinary answer (never evidence); in the memory-only path they ARE the evidence
        memories = [] if memory_only else (state.get("memories") or [])
        history = state.get("history") or []
        res = self.llm.generate_structured(
            task="generate_answer",
            system=p_answer.system_for(memories=bool(memories), history=bool(history), memory_only=memory_only),
            user=p_answer.build_user(self._q(state), evidence, [] if memory_only else missing,
                                     state.get("correction_issues") or None, memories=memories or None,
                                     history=history or None),
            schema=AnswerOut, temperature=0.2)
        out: AnswerOut = res.parsed
        # facts that were put into this prompt, whether as tailoring context or (memory-only) as the evidence itself
        memory_count = len(memories) + (len(evidence) if memory_only else 0)
        update = {"answer": out.answer, "citations": [{"id": c} for c in out.citations],
                  "usage": [_usage("generate_answer", res)],
                  "validation": {"draft_used_external": out.used_external}}
        extra: dict = {}
        if self.memory is not None:
            extra = {"memory_items": memory_count, "history_messages": len(history)}
            update["memory_used"] = memory_count
        if memory_only and out.nothing_saved:
            if out.citations or gates.cited_ids(out.answer):
                # contradictory: "nothing saved" yet it cites a fact. Not accepted; validate_answer fails it deterministically
                update["validation"]["nothing_saved_conflict"] = True
                extra["nothing_saved"] = "rejected_citation"
            else:
                # accepted: the model's free text is DROPPED and the fixed no_memory message is shown (see abstain), so
                # nothing the model wrote can reach the user as a claim about them
                update.update(nothing_saved=True, abstain_reason="no_memory", citations=[])
                extra["nothing_saved"] = "accepted"
        update["trace"] = [_event("generate_answer", t, evidence_ids=[e["id"] for e in evidence], cited=out.citations,
                                  attempt=state.get("correction_count", 0) + 1, llm_called=True, **extra)]
        return update

    def validate_answer(self, state: AgentState) -> dict:
        t = time.perf_counter()
        evidence = self._evidence_for_answer(state)
        available = {e["id"] for e in evidence}
        answer = state.get("answer", "")
        declared = [c["id"] for c in state.get("citations", [])]
        issues = gates.check_citations(answer, declared, available, state.get("validation", {}).get("draft_used_external", False))
        if state.get("validation", {}).get("nothing_saved_conflict"):
            issues.append("nothing_saved cannot be combined with citations: either answer from the saved facts and cite "
                          "them, or set nothing_saved and cite nothing")
        if gates.contains_secret(answer):
            issues.append("the answer contains something that looks like a credential")
        usage: list[dict] = []
        llm_called = False
        if not issues:                       # deterministic checks passed: ask the independent LLM validator
            context = [] if self._memory_only(state) else (state.get("memories") or [])
            res = self.llm.generate_structured(task="validate", system=p_validate.system_for(bool(context)),
                                               user=p_validate.build_user(self._q(state), evidence, answer,
                                                                          memories=context or None),
                                               schema=ValidateOut)
            llm_called = True
            usage.append(_usage("validate", res))
            if not res.parsed.passed:
                issues.extend(res.parsed.issues or ["the validator rejected the answer"])
                issues.extend(f"unsupported: {c}" for c in res.parsed.unsupported_claims)
        passed = not issues
        update: dict = {"validation": {"passed": passed, "issues": issues}, "usage": usage,
                        "trace": [_event("validate_answer", t, passed=passed, issues=issues, llm_called=llm_called,
                                         deterministic_checks="citations,secrets")]}
        if passed:
            by_id = {e["id"]: e for e in evidence}
            cited = gates.cited_ids(answer)
            update["citations"] = [self._citation(by_id[c]) for c in cited if c in by_id]
            update["outcome"] = "answered"
        else:
            update["correction_count"] = state.get("correction_count", 0) + 1
            update["correction_issues"] = issues
        return update

    @staticmethod
    def _citation(e: dict) -> dict:
        if e["source"] == "memory":                     # a remembered fact: an id and category, not the text
            return {"id": e["id"], "source_type": "memory", "memory_id": e["memory_id"], "category": e["category"]}
        if e["source"] == "internal":
            return {"id": e["id"], "source_type": "internal", "document_id": e["document_id"], "document": e["title"],
                    "section": e["section"], "page": e["page"], "chunk_id": e["chunk_id"]}
        return {"id": e["id"], "source_type": "external", "url": e["url"], "title": e["title"], "domain": e["domain"]}

    # ------------------------------------------------------------------ 7. abstain (fixed text, no LLM) and audit
    def abstain(self, state: AgentState) -> dict:
        t = time.perf_counter()
        update: dict = {}
        gate_info: dict = {}
        route = state.get("classification", {}).get("route")
        if ("external_decision" not in state and route not in (None, "unrelated")
                and not self._memory_only(state)):
            # the router skipped the web without running external_search: record the same gate decision it used
            d = gates.decide_external(route, state.get("private_grade"), state["original_query"])
            state = {**state, "external_decision": {"allowed": d.allowed, "reason": d.reason}}
            update["external_decision"] = state["external_decision"]
            gate_info = {"external_gate": {"allowed": d.allowed, "reason": d.reason}, **self._gate_facts(state)}
        reason = state.get("abstain_reason") or self._abstain_reason(state)
        update.update({"answer": ABSTAIN_MESSAGES[reason], "citations": [], "outcome": "abstained",
                       "abstain_reason": reason, "trace": [_event("abstain", t, reason=reason, **gate_info)]})
        return update

    def _abstain_reason(self, state: AgentState) -> str:
        if self._memory_only(state):
            # a question about the user can carry any route label (the classifier may call it 'unrelated'): the reason
            # is about the memory path, never "out of scope"
            if state.get("memories") and state.get("correction_count", 0) and state.get("validation", {}).get("passed") is False:
                return "validation_failed"
            return "no_memory"
        if state.get("classification", {}).get("route") == "unrelated":
            return "out_of_scope"
        if state.get("correction_count", 0) and state.get("validation", {}).get("passed") is False:
            return "validation_failed"
        decision = state.get("external_decision") or {}
        if decision.get("allowed") and (state.get("external_error") or not state.get("external_results")):
            return "external_unavailable" if state.get("external_error") else "no_evidence"
        if decision and not decision.get("allowed") and "company-specific" in decision.get("reason", ""):
            return "internal_only"
        return "no_evidence"

    # ------------------------------------------------------------------ 7b. memory write (after a validated answer)
    def memory_write(self, state: AgentState) -> dict:
        """Propose facts from the user's own message and store the ones the deterministic rules accept. Runs after the
        answer exists, so a failure here (quota, outage) never changes or loses the answer: it is recorded and skipped."""
        t = time.perf_counter()
        out = self.memory.write_after_turn(state["user_id"], state["original_query"],
                                           request_id=state["request_id"], thread_id=state.get("thread_id"))
        return {"memory_written": out.written, "memory_action": out.action, "usage": out.usage,
                "trace": [_event("memory_write", t, action=out.action, added=out.added, superseded=out.superseded,
                                 skipped=out.skipped, rejected=out.rejected, categories=out.categories,
                                 llm_called=bool(out.usage), **({"model": out.model} if out.model else {}))]}

    def audit_log(self, state: AgentState) -> dict:
        t = time.perf_counter()
        write_audit(self.conn, build_audit_record(state), self.settings.audit_store_query_text)
        return {"trace": [_event("audit_log", t, request_id=state["request_id"])]}


def build_audit_record(state: AgentState, error: str | None = None) -> AuditRecord:
    cls = state.get("classification", {})
    usage = state.get("usage", [])
    ext = state.get("external_decision") or {}
    return AuditRecord(
        request_id=state["request_id"], user_id=state["user_id"], role=state.get("user_role"),
        department=state.get("department"), thread_id=state.get("thread_id"), query=state.get("original_query", ""),
        route=cls.get("route"), credential_rule=cls.get("credential_rule"),
        retrieval_mode=(state.get("retrieval") or {}).get("mode"),
        grade_verdict=(state.get("private_grade") or {}).get("verdict"), rewrite_count=state.get("rewrite_count"),
        external_decision=("allowed" if ext.get("allowed") else "blocked") if ext else None,
        external_query_sanitized=(state.get("external_query") or {}).get("query") or None,
        validation_result=None if "validation" not in state or "passed" not in state["validation"]
        else ("passed" if state["validation"]["passed"] else "failed"),
        correction_count=state.get("correction_count"),
        outcome="error" if error else state.get("outcome", "abstained"), abstain_reason=state.get("abstain_reason"),
        llm_calls=len(usage), input_tokens=sum(u["input_tokens"] for u in usage),
        output_tokens=sum(u["output_tokens"] for u in usage),
        latency_ms=int((time.perf_counter() - state["started_at"]) * 1000) if "started_at" in state else 0,
        error=error, trace=state.get("trace", []),
        memory_used=state.get("memory_used"), memory_written=state.get("memory_written"),
        memory_action=state.get("memory_action"),
    )
