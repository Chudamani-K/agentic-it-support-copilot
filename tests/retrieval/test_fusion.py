from copilot.retrieval.fusion import rrf_fuse
from copilot.retrieval.models import Candidate, ChunkRecord


def cand(n, dense=None, bm25=None):
    rec = ChunkRecord(vector_id=n, chunk_id=f"c{n}", document_id="d", document_name="d.txt", document_version=1,
                      category=None, department="all", access_level="internal", page_number=None,
                      section_title="s", text=f"t{n}")
    return Candidate(chunk=rec, dense_rank=dense, dense_score=0.5 if dense else None,
                     bm25_rank=bm25, bm25_score=1.0 if bm25 else None)


def test_rrf_scores_match_the_formula():
    d = [cand(1, dense=1), cand(2, dense=2)]
    b = [cand(2, bm25=1), cand(3, bm25=2)]
    out = rrf_fuse({"dense": d, "bm25": b}, k=60)
    by_id = {c.chunk_id: c for c in out}
    assert by_id["c2"].rrf_score == 1 / 62 + 1 / 61
    assert by_id["c1"].rrf_score == 1 / 61
    assert by_id["c3"].rrf_score == 1 / 62
    assert [c.chunk_id for c in out] == ["c2", "c1", "c3"]
    assert [c.rrf_rank for c in out] == [1, 2, 3]


def test_a_chunk_in_both_lists_keeps_both_ranks_and_is_deduplicated():
    out = rrf_fuse({"dense": [cand(1, dense=3)], "bm25": [cand(1, bm25=1)]})
    assert len(out) == 1 and out[0].dense_rank == 3 and out[0].bm25_rank == 1
    assert out[0].sources == ["dense", "bm25"]


def test_ties_break_by_best_rank_then_vector_id():
    out = rrf_fuse({"dense": [cand(5, dense=1)], "bm25": [cand(4, bm25=1)]})
    assert [c.chunk.vector_id for c in out] == [4, 5]


def test_weights_and_limit():
    out = rrf_fuse({"dense": [cand(1, dense=1)], "bm25": [cand(2, bm25=1)]}, weights={"bm25": 2.0}, limit=1)
    assert [c.chunk_id for c in out] == ["c2"]


def test_empty_inputs():
    assert rrf_fuse({"dense": [], "bm25": []}) == []
    only = rrf_fuse({"dense": [cand(1, dense=1)], "bm25": []})
    assert len(only) == 1
