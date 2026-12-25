import pytest

from copilot.auth import scope_for
from copilot.retrieval.bm25 import Bm25Cache, tokenize
from rhelpers import CORPUS, SCOPES, load
from envs import Env


def names(cands):
    return {c.chunk.document_name for c in cands}


def test_tokenizer_keeps_codes_whole_and_emits_parts():
    assert "gc-5003" in tokenize("Error GC-5003 appears")
    assert {"gc", "5003"} <= set(tokenize("GC-5003"))
    assert "0x80070643" in tokenize("fails with 0x80070643")
    assert "wi-fi" in tokenize("the Wi-Fi network")
    assert "the" not in tokenize("the vpn") and "vpn" in tokenize("the vpn")


def test_exact_error_code_is_found_by_bm25(stack):
    hits, info = stack.retriever.bm25.search("GC-5003", SCOPES["it_staff_it"], 5)
    assert hits and hits[0].chunk.document_name in {"vpn.txt", "runbook.txt"}
    assert hits[0].bm25_rank == 1 and hits[0].bm25_score > 0
    assert [h.bm25_rank for h in hits] == list(range(1, len(hits) + 1))


def test_no_match_returns_nothing_not_random_chunks(stack):
    hits, _ = stack.retriever.bm25.search("zebra giraffe", SCOPES["admin"], 5)
    assert hits == []


def test_empty_and_stopword_only_queries_return_nothing(stack):
    for q in ("", "   ", "the a of"):
        assert stack.retriever.bm25.search(q, SCOPES["admin"], 5)[0] == []


def test_scope_isolation_bm25_never_returns_unauthorized_chunks(stack):
    employee, _ = stack.retriever.bm25.search("firewall admin credentials vault", SCOPES["employee_it"], 10)
    assert "runbook.txt" not in names(employee)           # confidential
    assert "hr.txt" not in names(employee)                # other department
    staff, _ = stack.retriever.bm25.search("firewall admin credentials vault", SCOPES["it_staff_it"], 10)
    assert "runbook.txt" in names(staff)
    hr, _ = stack.retriever.bm25.search("annual leave portal", SCOPES["employee_hr"], 10)
    assert "hr.txt" in names(hr)
    it, _ = stack.retriever.bm25.search("annual leave portal", SCOPES["employee_it"], 10)
    assert "hr.txt" not in names(it)


def test_index_is_built_only_from_authorized_chunks(stack):
    small = stack.cache.get(SCOPES["employee_it"])
    big = stack.cache.get(SCOPES["admin"])
    assert 0 < small.size < big.size


def test_cache_hit_then_rebuild_on_corpus_change(stack):
    scope = SCOPES["admin"]
    stack.cache.get(scope)
    before = stack.cache.stats.rebuilds
    stack.cache.get(scope)
    stack.cache.get(scope)
    assert stack.cache.stats.rebuilds == before and stack.cache.stats.hits >= 2
    stack.env.service.ingest(b"# New\n\nA brand new quarantine procedure for printers.", "new.txt",
                             category="IT", department="all", access_level="internal")
    stack.cache.get(scope)
    assert stack.cache.stats.rebuilds == before + 1


def _search(stack, q, scope="admin"):
    return stack.retriever.bm25.search(q, SCOPES[scope], 5)[0]


def test_ingest_makes_new_content_searchable(stack):
    assert _search(stack, "quarantine printers") == []
    stack.env.service.ingest(b"# New\n\nA brand new quarantine procedure for printers.", "new.txt",
                             category="IT", department="all", access_level="internal")
    assert "new.txt" in names(_search(stack, "quarantine printers"))


def test_delete_removes_content_from_a_warm_cache(stack):
    assert "mfa.txt" in names(_search(stack, "authenticator cloud backup"))
    stack.env.service.delete_document(stack.doc_ids["mfa.txt"])
    assert "mfa.txt" not in names(_search(stack, "authenticator cloud backup"))


def test_new_version_replaces_old_in_a_warm_cache(stack):
    assert "mfa.txt" in names(_search(stack, "authenticator cloud backup"))
    r = stack.env.service.ingest(b"# MFA Guide\n\n## Hardware keys\n\nUse a hardware security key for sign in.",
                                 "mfa.txt", category="Security", department="all", access_level="internal",
                                 replaces_document_id=stack.doc_ids["mfa.txt"])
    assert r.status == "indexed" and r.version == 2
    assert _search(stack, "authenticator cloud backup") == []
    assert "mfa.txt" in names(_search(stack, "hardware security key"))


def test_reindex_keeps_results_and_bumps_version(stack):
    before = stack.cache.get(SCOPES["admin"]).corpus_version
    stack.env.service.reindex_document(stack.doc_ids["vpn.txt"])
    assert stack.cache.get(SCOPES["admin"]).corpus_version > before
    assert "vpn.txt" in names(_search(stack, "GC-4001 authentication failed"))
    live = {r["document_name"] for r in stack.env.conn.execute(
        "SELECT d.document_name FROM chunks c JOIN documents d ON d.document_id=c.document_id AND d.version=c.version "
        "WHERE d.status='indexed'")}
    assert "vpn.txt" in live


def test_lru_evicts_least_recently_used_scope(tmp_path):
    env = Env(tmp_path)
    load(env)
    cache = Bm25Cache(env.conn, max_scopes=2)
    a, b, c = scope_for("employee", "it"), scope_for("employee", "hr"), scope_for("admin", "it")
    cache.get(a); cache.get(b); cache.get(a)          # b is now least recent
    cache.get(c)
    assert cache.stats.evictions == 1
    rebuilds = cache.stats.rebuilds
    cache.get(a)                                       # still cached
    assert cache.stats.rebuilds == rebuilds
    cache.get(b)                                       # was evicted -> rebuilt
    assert cache.stats.rebuilds == rebuilds + 1


def test_bm25_ordering_is_deterministic(stack):
    runs = [[c.chunk.vector_id for c in _search(stack, "vpn gateway")] for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]


def test_filters_narrow_before_top_k(stack):
    from copilot.retrieval.dense import Filters
    hits, _ = stack.retriever.bm25.search("vpn", SCOPES["admin"], 5, Filters(categories=("Runbook",)))
    assert hits and names(hits) == {"runbook.txt"}
