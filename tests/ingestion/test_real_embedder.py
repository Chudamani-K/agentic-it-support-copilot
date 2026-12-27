"""Smoke tests with the real all-MiniLM-L6-v2 model and the demo corpus.

Skipped automatically when the model cannot be loaded (no sentence-transformers, or no network on
first use). Set REQUIRE_REAL_MODEL=1 to turn a skip into a failure (used when verifying a machine).
These are sanity checks of the ingestion stack, not retrieval-quality evaluation (the retrieval and answer evaluations do that).
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from envs import Env
from copilot.ingestion.embeddings import Embedder

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.real_model


@pytest.fixture(scope="module")
def real_embedder():
    try:
        embedder = Embedder("sentence-transformers/all-MiniLM-L6-v2")
        embedder.dim  # forces the model load
    except Exception as exc:
        if os.environ.get("REQUIRE_REAL_MODEL") == "1":
            raise
        pytest.skip(f"real embedding model unavailable ({type(exc).__name__}: {str(exc)[:80]})")
    return embedder


def test_model_properties(real_embedder):
    assert real_embedder.dim == 384
    assert real_embedder.max_seq_length == 256               # the truncation limit that drives chunk size
    v = real_embedder.encode(["connect to the vpn", "reset my password"])
    assert v.shape == (2, 384) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert real_embedder.count_tokens("connect to the vpn") == 5       # connect, to, the, vp, ##n
    assert real_embedder.count_tokens("GC-5003") > 1          # word-pieces, not words


def test_count_tokens_is_correct_on_a_fresh_embedder_before_any_encode():
    """Regression: the shipped tokenizer.json pads/truncates to 128 until encode() resets it, which made
    the first document chunk into single characters. count_tokens must not depend on call order."""
    fresh = Embedder("sentence-transformers/all-MiniLM-L6-v2")
    try:
        fresh.dim
    except Exception:
        if os.environ.get("REQUIRE_REAL_MODEL") == "1":
            raise
        pytest.skip("real embedding model unavailable")
    assert fresh.count_tokens("connect to the vpn") == 5
    assert fresh.count_tokens("a") == 1
    assert fresh.count_tokens("x " * 300) == 300                 # not capped at 128 or 256
    fresh.encode(["warm up"])
    assert fresh.count_tokens("connect to the vpn") == 5          # and still correct after encode()
    assert fresh.count_tokens("x " * 300) == 300


def test_first_ingested_document_is_chunked_sanely_with_a_fresh_embedder(tmp_path):
    fresh = Embedder("sentence-transformers/all-MiniLM-L6-v2")
    try:
        fresh.dim
    except Exception:
        if os.environ.get("REQUIRE_REAL_MODEL") == "1":
            raise
        pytest.skip("real embedding model unavailable")
    env = Env(tmp_path, embedder=fresh, chunk_size_tokens=250, chunk_overlap_tokens=40, min_chunk_tokens=40)
    path = ROOT / "sample_docs" / "vpn_connection_guide.txt"
    res = env.service.ingest(path.read_bytes(), path.name, category="network", department="all",
                             access_level="internal")
    assert res.status == "indexed"
    assert 2 <= res.chunk_count <= 15, res.chunk_count
    shortest = min(len(r["text"]) for r in env.conn.execute("SELECT text FROM chunks"))
    assert shortest > 30, "single-character chunks indicate a tokenizer state bug"


def test_long_input_is_truncated_by_the_model_not_rejected(real_embedder):
    """Guards the truncation behavior the chunk-size default depends on (and a past regression)."""
    words = " ".join(f"word{i}" for i in range(700))
    vec = real_embedder.encode([words])                          # must not raise
    assert vec.shape == (1, 384)
    assert real_embedder.max_seq_length == 256                   # loading/using it did not change the limit
    prefix, count = [], 0
    for w in words.split():                                      # the first 254 word-pieces carry the whole embedding
        n = real_embedder.count_tokens(w)
        if count + n > 254:
            break
        prefix.append(w)
        count += n
    assert float(vec[0] @ real_embedder.encode([" ".join(prefix)])[0]) > 0.999


def test_similar_sentences_are_closer_than_unrelated_ones(real_embedder):
    a, b, c = real_embedder.encode(["How do I connect to the VPN?", "Steps to join the company VPN from home",
                                    "The cafeteria serves lunch at noon"])
    assert float(a @ b) > float(a @ c) + 0.2


@pytest.fixture(scope="module")
def corpus(real_embedder, tmp_path_factory):
    env = Env(tmp_path_factory.mktemp("real"), embedder=real_embedder, chunk_size_tokens=250,
              chunk_overlap_tokens=40, min_chunk_tokens=40)
    manifest = json.loads((ROOT / "sample_docs" / "manifest.json").read_text(encoding="utf-8"))
    results = {}
    for entry in manifest:
        path = ROOT / "sample_docs" / entry["file"]
        results[entry["file"]] = env.service.ingest(
            path.read_bytes(), path.name, category=entry["category"], department=entry["department"],
            access_level=entry["access_level"])
    return env, results


def test_whole_demo_corpus_ingests(corpus):
    env, results = corpus
    assert {r.status for r in results.values()} == {"indexed"}, {k: v.message for k, v in results.items()}
    assert env.store.ntotal == sum(r.chunk_count for r in results.values())


def test_no_chunk_exceeds_the_embedders_reading_window(corpus):
    env, _ = corpus
    counts = [r["token_count"] for r in env.conn.execute("SELECT token_count FROM chunks")]
    assert max(counts) <= 254, "a chunk would be silently truncated by the embedder"


def test_every_demo_document_has_a_sensible_chunk_count(corpus):
    _, results = corpus
    for name, r in results.items():
        assert 1 <= r.chunk_count <= 15, (name, r.chunk_count)


def test_demo_credentials_are_redacted(corpus):
    env, results = corpus
    assert results["service_desk_runbook.txt"].secrets_redacted >= 1
    all_text = " ".join(r["text"] for r in env.conn.execute("SELECT text FROM chunks"))
    assert "Winter#2026" not in all_text


@pytest.mark.parametrize("question,expected_file", [
    ("How do I connect to the company VPN from Windows?", "vpn_connection_guide.txt"),
    ("What does error GC-5003 mean?", "vpn_connection_guide.txt"),
    ("I got a new phone, how do I move my authenticator?", "mfa_guidelines.txt"),
    ("How often do passwords expire?", "password_policy.txt"),
    ("Teams will not sign in", "teams_usage_guidelines.txt"),
])
def test_expected_document_appears_in_top_three_dense_hits(corpus, real_embedder, question, expected_file):
    env, _ = corpus
    hits = env.store.search_raw(real_embedder.encode([question])[0], 3)
    names = []
    for vector_id, _score in hits:
        row = env.conn.execute(
            "SELECT d.document_name FROM chunk_vectors v JOIN chunks c ON c.chunk_id=v.chunk_id "
            "JOIN documents d ON d.document_id=c.document_id AND d.version=c.version WHERE v.vector_id=?",
            (vector_id,)).fetchone()
        names.append(row["document_name"])
    assert expected_file in names, names
