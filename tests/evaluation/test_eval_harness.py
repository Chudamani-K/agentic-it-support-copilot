"""Dataset sanity and harness checks. Uses the fake embedder: it validates the labels and the plumbing,
not retrieval quality (real-model numbers come from eval/run_retrieval_eval.py)."""
import collections
import json
from pathlib import Path

import pytest

from copilot.auth import scope_for
from copilot.evaluation.retrieval_eval import (format_markdown, ingest_corpus, load_dataset, relevant_chunk_ids,
                                               run_retrieval_eval)
from copilot.retrieval.retriever import HybridRetriever
from envs import Env
from rhelpers import FakeReranker

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "sample_docs"
DATASET = ROOT / "src" / "copilot" / "evaluation" / "datasets" / "retrieval_dataset.jsonl"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    env = Env(tmp_path_factory.mktemp("eval"), chunk_size_tokens=250, chunk_overlap_tokens=40, min_chunk_tokens=40)
    ingest_corpus(env.service, SAMPLES)
    return env, HybridRetriever(env.conn, env.embedder, env.store, env.settings, FakeReranker()), load_dataset(DATASET)


def test_dataset_shape(world):
    _, _, rows = world
    assert 40 <= len(rows) <= 80
    cats = collections.Counter(r["category"] for r in rows)
    assert {"direct", "paraphrase", "exact_term", "error_code", "it_staff_only", "restricted_employee",
            "unanswerable", "legacy"} <= set(cats)
    assert all(r["role"] in ("employee", "it_staff", "admin") for r in rows)
    assert len({r["question"] + r["role"] for r in rows}) == len(rows)


def test_every_answerable_label_matches_a_chunk_the_role_may_see(world):
    env, _, rows = world
    for r in rows:
        if r["category"] in ("unanswerable", "restricted_employee"):
            assert r["relevant"] == []
            continue
        ids = relevant_chunk_ids(env.conn, r["relevant"])
        assert ids, r
        scope = scope_for(r["role"], r["department"])
        sql, params = scope.sql("d")
        visible = {x["chunk_id"] for x in env.conn.execute(
            "SELECT c.chunk_id FROM chunks c JOIN documents d ON d.document_id=c.document_id AND d.version=c.version "
            f"WHERE {sql}", params)}
        assert ids <= visible, f"{r['id']} is labeled with a chunk its role cannot see"


def test_restricted_employee_questions_have_a_matching_it_staff_question(world):
    _, _, rows = world
    staff = {r["question"] for r in rows if r["category"] == "it_staff_only"}
    restricted = [r["question"] for r in rows if r["category"] == "restricted_employee"]
    assert sum(q in staff for q in restricted) >= 3


def test_harness_runs_all_modes_and_reports_no_leaks(world):
    _, retriever, rows = world
    report = run_retrieval_eval(retriever, rows)
    assert set(report["modes"]) == {"dense", "bm25", "hybrid", "hybrid_rerank"}
    assert report["acl_leaks"] == 0
    for mode, data in report["modes"].items():
        assert 0.0 <= data["overall"]["mrr"] <= 1.0
        assert data["n_ranked_questions"] == sum(r["category"] not in ("unanswerable", "restricted_employee") for r in rows)
    json.dumps(report)                                                       # serializable
    assert "| hybrid_rerank |" in format_markdown(report, {"embedder": "fake"})
    # bm25 should handle bare error codes with the fake embedder too (lexical, no model needed)
    assert report["modes"]["bm25"]["by_category"]["exact_term"]["recall@3"] >= 0.75


def test_harness_rejects_labels_that_match_nothing(world):
    _, retriever, rows = world
    bad = [{**rows[0], "relevant": [{"document": "vpn_connection_guide.txt", "phrase": "no such phrase anywhere"}]}]
    with pytest.raises(RuntimeError):
        run_retrieval_eval(retriever, bad)
