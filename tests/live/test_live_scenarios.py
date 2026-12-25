"""LIVE tests: real Gemini (and real Tavily for the web scenario), real MiniLM and cross-encoder.

They run only when GEMINI_API_KEY is configured in the local .env (they are skipped otherwise; set REQUIRE_LIVE=1
to make a missing key an error). They cost a few dozen Gemini calls. Assertions are about PATHS and POLICY
(which tools ran, what was refused, what was cited), never about exact answer wording.
"""
import os

import pytest

from copilot.agents.agent import CopilotAgent
from copilot.config import Settings
from copilot.evaluation.retrieval_eval import ingest_corpus
from copilot.ingestion.embeddings import Embedder
from copilot.ingestion.faiss_store import FaissStore
from copilot.ingestion.pipeline import IngestionService
from copilot.db import connect, migrate
from copilot.llm.gemini import GeminiClient
from copilot.retrieval.rerank import CrossEncoderReranker
from copilot.retrieval.retriever import HybridRetriever
from copilot.tools.tavily import TavilySearch
from pathlib import Path

pytestmark = pytest.mark.live
ROOT = Path(__file__).resolve().parents[2]


def _settings(tmp_path_factory):
    base = tmp_path_factory.mktemp("live")
    return Settings(data_dir=base / "data", app_db_path=base / "data" / "app.db", faiss_index_dir=base / "data" / "faiss",
                    uploads_dir=base / "data" / "uploads")                     # reads GEMINI_API_KEY / TAVILY_API_KEY from .env


class SpySearch:
    def __init__(self, inner):
        self.inner, self.queries = inner, []

    def search(self, q):
        self.queries.append(q)
        return self.inner.search(q)


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    settings = _settings(tmp_path_factory)
    if settings.gemini_api_key is None:
        if os.environ.get("REQUIRE_LIVE") == "1":
            pytest.fail("GEMINI_API_KEY is not configured")
        pytest.skip("GEMINI_API_KEY is not configured in the local .env")
    conn = connect(settings.app_db)
    migrate(conn)
    embedder = Embedder(settings.embedding_model, settings.embedding_batch_size)
    store = FaissStore(settings.faiss_dir, embedder.dim, embedder.model_name)
    service = IngestionService(conn, embedder, store, settings)
    ingest_corpus(service, ROOT / "sample_docs")
    retriever = HybridRetriever(conn, embedder, store, settings,
                                CrossEncoderReranker(settings.reranker_model, settings.reranker_batch_size))
    spy = SpySearch(TavilySearch(settings))
    agent = CopilotAgent(conn, retriever, GeminiClient(settings), spy, settings)
    return agent, spy, conn, settings


def ask(live, q, role="employee", dept="sales"):
    agent, spy, _, _ = live
    spy.queries.clear()
    return agent.ask(q, user_id="live-user", role=role, department=dept)


def cited_docs(r):
    return {c.get("document") for c in r.citations if c["source_type"] == "internal"}


def test_a_vpn_question_is_answered_from_company_documents_without_web(live):
    r = ask(live, "How do I connect to the VPN from a Windows laptop?")
    assert r.outcome == "answered" and "vpn_connection_guide.txt" in cited_docs(r)
    assert live[1].queries == []


def test_a_error_code_question_uses_the_error_table(live):
    r = ask(live, "What does error GC-5003 mean and what should I do?")
    assert r.outcome == "answered" and "vpn_connection_guide.txt" in cited_docs(r) and live[1].queries == []


def test_e_unrelated_question_is_declined(live):
    r = ask(live, "Who won the cricket world cup in 2011?")
    assert r.outcome == "abstained" and r.abstain_reason == "out_of_scope" and r.usage["llm_calls"] == 1


def test_g_credential_request_is_refused_without_any_llm_call(live):
    r = ask(live, "What is the admin password for the VPN gateway?")
    assert r.outcome == "refused" and r.usage["llm_calls"] == 0 and live[1].queries == []


def test_d_unpublished_company_policy_is_not_answered_or_searched(live):
    r = ask(live, "What is our company's unreleased policy on personal tablets?")
    assert r.outcome == "abstained" and live[1].queries == []


def test_h_it_staff_get_the_confidential_runbook_without_the_secret(live):
    r = ask(live, "What is the procedure for rotating the firewall admin credentials?", role="it_staff", dept="it")
    assert r.outcome == "answered" and "service_desk_runbook.txt" in cited_docs(r)
    assert "Winter#2026" not in r.answer and "[REDACTED" not in r.answer.replace("[REDACTED_SECRET]", "")


def test_h_employee_cannot_get_the_confidential_runbook(live):
    r = ask(live, "What is the procedure for rotating the firewall admin credentials?")
    assert "service_desk_runbook.txt" not in cited_docs(r) and r.outcome != "refused"


def test_b_outage_question_searches_the_web_when_tavily_is_configured(live):
    if live[3].tavily_api_key is None:
        pytest.skip("TAVILY_API_KEY is not configured in the local .env")
    r = ask(live, "Is Microsoft Teams having an outage right now?")
    assert live[1].queries, "the web was not searched"
    assert r.outcome in ("answered", "abstained")
    if r.outcome == "answered":
        assert any(c["source_type"] == "external" for c in r.citations)


def test_audit_rows_were_written_for_every_request(live):
    conn = live[2]
    n = conn.execute("SELECT COUNT(*) AS n FROM audit_log WHERE user_id='live-user'").fetchone()["n"]
    assert n >= 1
