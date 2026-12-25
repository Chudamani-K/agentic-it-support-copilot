import json

import pytest

from copilot.retrieval.dense import Filters
from copilot.retrieval.retriever import MODES, HybridRetriever
from rhelpers import SCOPES


def docs(result):
    return [c.chunk.document_name for c in result.final]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("scope_name", list(SCOPES))
def test_no_mode_ever_returns_an_unauthorized_chunk(stack, mode, scope_name):
    scope = SCOPES[scope_name]
    for q in ("firewall admin credentials", "GC-5003", "annual leave", "vpn", "guest wifi", "phone authenticator"):
        res = stack.retriever.retrieve(q, scope, mode)
        for c in res.final:
            assert scope.allows(c.chunk.access_level, c.chunk.department), (mode, scope_name, q, c.chunk.document_name)


def test_employee_cannot_see_confidential_or_other_department_in_any_mode(stack):
    for mode in MODES:
        res = stack.retriever.retrieve("firewall admin credentials in the vault leave", SCOPES["employee_it"], mode)
        assert not {"runbook.txt", "hr.txt"} & set(docs(res)), mode


def test_modes_run_only_their_stages(stack):
    s = SCOPES["admin"]
    stage_names = lambda m: [x.name for x in stack.retriever.retrieve("vpn", s, m).stages]
    assert stage_names("dense") == ["access_scope", "dense"]
    assert stage_names("bm25") == ["access_scope", "bm25"]
    assert stage_names("hybrid") == ["access_scope", "dense", "bm25", "rrf_fusion"]
    assert stage_names("hybrid_rerank") == ["access_scope", "dense", "bm25", "rrf_fusion", "rerank"]


def test_trace_is_json_serializable_and_matches_the_result(stack):
    res = stack.retriever.retrieve("GC-5003 gateway unreachable", SCOPES["it_staff_it"], "hybrid_rerank")
    trace = json.loads(json.dumps(res.to_trace()))
    assert trace["final"] == [c.chunk_id for c in res.final]
    rerank_stage = trace["stages"][-1]
    assert rerank_stage["name"] == "rerank" and rerank_stage["detail"]["model"] == "fake-reranker"
    assert [i["chunk_id"] for i in rerank_stage["items"]] == trace["final"]


def test_hybrid_finds_exact_code_documents(stack):
    res = stack.retriever.retrieve("GC-5003", SCOPES["it_staff_it"], "hybrid_rerank")
    assert set(docs(res)[:2]) <= {"vpn.txt", "runbook.txt"}


def test_rerank_stage_is_the_only_one_that_changes_order_by_cross_encoder(stack):
    s = SCOPES["admin"]
    hybrid = stack.retriever.retrieve("vpn gateway unreachable", s, "hybrid")
    calls = stack.reranker.calls
    stack.retriever.retrieve("vpn gateway unreachable", s, "hybrid_rerank")
    assert stack.reranker.calls == calls + 1
    assert hybrid.final[0].rerank_score is None


def test_rerank_mode_requires_a_reranker(stack):
    bare = HybridRetriever(stack.env.conn, stack.env.embedder, stack.env.store, stack.env.settings, None)
    with pytest.raises(RuntimeError):
        bare.retrieve("vpn", SCOPES["admin"], "hybrid_rerank")
    assert bare.retrieve("vpn", SCOPES["admin"], "hybrid").final


def test_invalid_mode_rejected(stack):
    with pytest.raises(ValueError):
        stack.retriever.retrieve("vpn", SCOPES["admin"], "nope")


def test_rerank_candidates_are_capped(stack):
    res = stack.retriever.retrieve("vpn", SCOPES["admin"], "hybrid_rerank", rerank_max_candidates=2)
    assert res.stages[-1].detail["candidates_in"] == 2 and len(res.final) <= 2


def test_evidence_takes_top_n(stack):
    res = stack.retriever.retrieve("vpn", SCOPES["admin"], "hybrid")
    assert stack.retriever.evidence(res, 2) == res.final[:2]


def test_filters_apply_in_every_mode(stack):
    for mode in MODES:
        res = stack.retriever.retrieve("vpn", SCOPES["admin"], mode, Filters(categories=("Runbook",)))
        assert set(docs(res)) <= {"runbook.txt"}, mode


def test_results_are_deterministic(stack):
    a = stack.retriever.retrieve("vpn gateway", SCOPES["admin"], "hybrid_rerank")
    b = stack.retriever.retrieve("vpn gateway", SCOPES["admin"], "hybrid_rerank")
    assert [c.chunk_id for c in a.final] == [c.chunk_id for c in b.final]
