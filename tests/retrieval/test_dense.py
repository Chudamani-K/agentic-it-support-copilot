import numpy as np
import pytest

from envs import Env
from copilot.auth import scope_for
from copilot.retrieval.dense import DenseRetriever, Filters, allowed_chunks, brute_force_search
from rhelpers import CORPUS, SCOPES, Stack, load

QUERIES = [
    "How do I connect to the VPN?", "GC-5003 gateway unreachable", "rotate firewall admin credentials in the vault",
    "move authenticator to a new phone", "annual leave HR portal", "guest wifi", "completely unrelated zebra words",
    "VPN", "temporary access pass", "escalate to the network team",
]


def ids_of(cands):
    return [c.chunk.vector_id for c in cands]


def oracle(stack, query, scope, top_k, filters=None):
    vec = stack.dense.embed_query(query)
    return [vid for vid, _ in brute_force_search(stack.env.conn, vec, scope, top_k, filters, stack.env.settings.faiss_score_decimals)]


@pytest.mark.parametrize("scope_name", list(SCOPES))
@pytest.mark.parametrize("top_k", [1, 3, 8, 50])
def test_dense_equals_brute_force_over_authorized_vectors_for_every_role(stack, scope_name, top_k):
    scope = SCOPES[scope_name]
    for q in QUERIES:
        got, _ = stack.dense.search(q, scope, top_k)
        assert ids_of(got) == oracle(stack, q, scope, top_k), (scope_name, q)


def test_scores_agree_with_the_reference_within_tolerance(stack):
    scope = SCOPES["admin"]
    q = "connect to the VPN"
    got, _ = stack.dense.search(q, scope, 5)
    ref = brute_force_search(stack.env.conn, stack.dense.embed_query(q), scope, 5)
    assert [c.chunk.vector_id for c in got] == [v for v, _ in ref]
    assert all(abs(c.dense_score - s) < 1e-5 for c, (_, s) in zip(got, ref))


def test_employee_never_receives_confidential_chunks_even_when_they_are_the_best_match(stack):
    q = "Rotate the firewall admin credentials in the vault GC-5003 escalate to the network team"
    got, stats = stack.dense.search(q, SCOPES["employee_it"], 10)
    assert got and all(c.chunk.access_level != "confidential" for c in got)
    assert stats.dropped_by_acl >= 1
    top_admin, _ = stack.dense.search(q, SCOPES["admin"], 1)
    assert top_admin[0].chunk.access_level == "confidential"           # it really was the best match
    staff, _ = stack.dense.search(q, SCOPES["it_staff_it"], 1)
    assert staff[0].chunk.document_name == "runbook.txt"


def test_department_scoping(stack):
    names = {c.chunk.document_name for c in stack.dense.search("annual leave HR portal", SCOPES["employee_it"], 20)[0]}
    assert "hr.txt" not in names
    names = {c.chunk.document_name for c in stack.dense.search("annual leave HR portal", SCOPES["employee_hr"], 20)[0]}
    assert "hr.txt" in names


def test_search_widens_until_enough_authorized_results_are_found(tmp_path):
    """30 confidential documents are all closer to the query than the single internal one."""
    env = Env(tmp_path, faiss_overfetch_factor=1)
    for i in range(30):
        env.service.ingest(f"# Secret {i}\n\nvpn gateway credentials rotation procedure {i} vpn vpn vpn".encode(),
                           f"secret{i}.txt", department="it", access_level="confidential")
    env.service.ingest(b"# Public\n\nvpn help for everyone", "help.txt", department="all", access_level="internal")
    s = Stack(env)
    got, stats = s.dense.search("vpn gateway credentials rotation procedure vpn vpn", scope_for("employee", "it"), 1)
    assert [c.chunk.document_name for c in got] == ["help.txt"]
    assert stats.widened and stats.fetches > 1 and stats.dropped_by_acl >= 30
    assert ids_of(got) == oracle(s, "vpn gateway credentials rotation procedure vpn vpn", scope_for("employee", "it"), 1)


def test_ties_are_broken_by_ascending_vector_id_and_boundary_ties_widen_the_search(tmp_path):
    """Seven chunks with bit-identical vectors (inserted directly, since identical files are deduplicated)."""
    import numpy as np

    from copilot.db import transaction

    env = Env(tmp_path, faiss_overfetch_factor=1)
    env.service.ingest(b"# Base\n\nsome base text here for the tie test", "base.txt", department="all")
    row = env.conn.execute("SELECT v.vector_id, v.embedding, c.document_id, c.version FROM chunk_vectors v "
                           "JOIN chunks c USING(chunk_id)").fetchone()
    vec = np.frombuffer(row["embedding"], dtype="<f4")
    ids = [row["vector_id"]]
    for i in range(1, 7):
        chunk_id = f"{row['document_id']}:v1:{i:04d}"
        with transaction(env.conn):
            env.conn.execute("INSERT INTO chunks (chunk_id, document_id, version, chunk_index, page_number, "
                             "section_title, text, token_count) VALUES (?,?,?,?,?,?,?,?)",
                             (chunk_id, row["document_id"], row["version"], i, 1, "t", f"dup {i}", 3))
            cur = env.conn.execute("INSERT INTO chunk_vectors (chunk_id, embedding, embedding_model) VALUES (?,?,?)",
                                   (chunk_id, vec.tobytes(), env.embedder.model_name))
            ids.append(cur.lastrowid)
    env.store.add(np.array(ids[1:], dtype="int64"), np.tile(vec, (6, 1)))
    s = Stack(env)
    scope = scope_for("employee", "it")
    query = "some base text here for the tie test"
    for top_k in (1, 2, 3, 5, 7):
        got, _ = s.dense.search(query, scope, top_k)
        assert ids_of(got) == sorted(ids)[:top_k], top_k            # ties resolved by ascending vector_id
        assert ids_of(got) == oracle(s, query, scope, top_k)
    _, stats = s.dense.search(query, scope, 2)
    assert stats.widened            # the initial window (2) ended inside the tie, so it had to widen


def test_results_are_identical_across_repeated_runs(stack):
    scope = SCOPES["it_staff_it"]
    runs = [ids_of(stack.dense.search("connect to the VPN gateway", scope, 6)[0]) for _ in range(5)]
    assert all(r == runs[0] for r in runs)


def test_equality_with_reference_after_add_update_delete_reindex_and_restart(tmp_path):
    env = Env(tmp_path)
    ids = load(env)
    s = Stack(env)
    scope = SCOPES["admin"]

    def check(label):
        for q in QUERIES[:5]:
            assert ids_of(s.dense.search(q, scope, 6)[0]) == oracle(s, q, scope, 6), (label, q)

    check("initial")
    env.service.ingest((VPN_V2 := "# VPN Guide\n\n## Connect\n\nNew client text: connect with GlobalConnect 5.\n").encode(),
                       "vpn.txt", category="Network", department="all", access_level="internal",
                       replaces_document_id=ids["vpn.txt"])
    check("update")
    env.service.reindex_document(ids["mfa.txt"])
    check("reindex")
    env.service.delete_document(ids["hr.txt"])
    check("delete")
    env.restart()
    s = Stack(env)
    check("restart")


def test_extra_filters_only_narrow_results(stack):
    scope = SCOPES["admin"]
    base, _ = stack.dense.search("vpn", scope, 20)
    narrowed, _ = stack.dense.search("vpn", scope, 20, Filters(categories=("Network",)))
    assert {c.chunk.category for c in narrowed} == {"Network"}
    assert set(ids_of(narrowed)) < set(ids_of(base))
    assert ids_of(narrowed) == oracle(stack, "vpn", scope, 20, Filters(categories=("Network",)))
    one = Filters(document_ids=(stack.doc_ids["mfa.txt"],))
    assert {c.chunk.document_name for c in stack.dense.search("vpn", scope, 20, one)[0]} == {"mfa.txt"}
    assert stack.dense.search("vpn", scope, 20, Filters(categories=()))[0] == []
    # a filter can never widen access: employee asking for the runbook's category still gets nothing
    assert stack.dense.search("firewall", SCOPES["employee_it"], 20, Filters(categories=("Runbook",)))[0] == []


def test_superseded_and_deleted_documents_are_never_returned(tmp_path):
    env = Env(tmp_path)
    ids = load(env)
    s = Stack(env)
    env.service.ingest(b"# VPN Guide\n\nbrand new content about the VPN client\n", "vpn.txt", category="Network",
                       department="all", access_level="internal", replaces_document_id=ids["vpn.txt"])
    got, _ = s.dense.search("VPN", SCOPES["admin"], 50)
    assert {c.chunk.document_version for c in got if c.chunk.document_name == "vpn.txt"} == {2}
    env.service.delete_document(ids["notice.txt"])
    assert "notice.txt" not in {c.chunk.document_name for c in s.dense.search("guest wifi", SCOPES["admin"], 50)[0]}


def test_empty_index_and_small_corpus(tmp_path):
    env = Env(tmp_path)
    s = Stack(env)
    assert s.dense.search("anything", SCOPES["admin"], 5)[0] == []
    load(env, CORPUS[:1])
    got, _ = s.dense.search("vpn", SCOPES["admin"], 50)
    assert 1 <= len(got) <= 50 and len(got) == len(set(ids_of(got)))


def test_unauthorized_vector_ids_are_rejected_by_the_sqlite_check_even_if_faiss_returns_them(stack):
    all_ids = [r["vector_id"] for r in stack.env.conn.execute("SELECT vector_id FROM chunk_vectors")]
    allowed = allowed_chunks(stack.env.conn, all_ids, SCOPES["employee_it"])
    assert allowed and all(c.access_level != "confidential" and c.document_name != "hr.txt" for c in allowed.values())
