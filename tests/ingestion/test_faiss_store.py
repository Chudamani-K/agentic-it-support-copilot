import numpy as np
import pytest

from copilot.ingestion.faiss_store import FaissStore, IndexError_

DIM = 384


def unit_vectors(n, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, DIM)).astype("float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def new_store(path, model="m1"):
    store = FaissStore(path, DIM, model)
    store.load_or_create()
    return store


def test_add_search_and_exact_self_match(tmp_path):
    store, vecs = new_store(tmp_path), unit_vectors(20)
    store.add(np.arange(100, 120), vecs)
    assert store.ntotal == 20
    hits = store.search_raw(vecs[3], 3)
    assert hits[0][0] == 103 and hits[0][1] == pytest.approx(1.0, abs=1e-5)
    assert store.ids() == set(range(100, 120))


def test_add_validates_shape_and_duplicate_ids(tmp_path):
    store = new_store(tmp_path)
    store.add(np.array([1, 2]), unit_vectors(2))
    with pytest.raises(IndexError_):
        store.add(np.array([2, 3]), unit_vectors(2, 1))      # id 2 already present
    with pytest.raises(IndexError_):
        store.add(np.array([5, 5]), unit_vectors(2, 2))      # duplicate inside the call
    with pytest.raises(IndexError_):
        store.add(np.array([9]), np.zeros((1, 10), "float32"))  # wrong dimension


def test_remove_ids(tmp_path):
    store = new_store(tmp_path)
    store.add(np.arange(5), unit_vectors(5))
    assert store.remove([1, 3, 99]) == 2
    assert store.ids() == {0, 2, 4}
    assert store.remove([]) == 0


def test_save_load_round_trip_survives_restart(tmp_path):
    store, vecs = new_store(tmp_path), unit_vectors(30)
    store.add(np.arange(30), vecs)
    store.save(corpus_version=7)
    again = FaissStore(tmp_path, DIM, "m1")
    result = again.load_or_create()
    assert result.status == "loaded" and again.ntotal == 30
    assert again.search_raw(vecs[8], 1)[0][0] == 8
    assert np.allclose(again.reconstruct(8), vecs[8], atol=1e-6)
    assert again.id_checksum() == store.id_checksum()


def test_save_leaves_no_temp_files_and_replaces_atomically(tmp_path):
    store = new_store(tmp_path)
    store.add(np.arange(3), unit_vectors(3))
    store.save()
    store.add(np.arange(3, 6), unit_vectors(3, 1))
    store.save()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["index.faiss", "index.meta.json"]


def test_leftover_tmp_files_are_cleaned_at_load(tmp_path):
    store = new_store(tmp_path)
    store.add(np.arange(3), unit_vectors(3))
    store.save()
    (tmp_path / "index.faiss.tmp").write_bytes(b"half written")
    again = FaissStore(tmp_path, DIM, "m1")
    assert again.load_or_create().status == "loaded"
    assert not (tmp_path / "index.faiss.tmp").exists()


def test_corrupt_file_reports_needs_rebuild_and_reconcile_rebuilds(tmp_path):
    vecs = unit_vectors(6)
    store = new_store(tmp_path)
    store.add(np.arange(10, 16), vecs)
    store.save()
    (tmp_path / "index.faiss").write_bytes(b"garbage bytes")
    again = FaissStore(tmp_path, DIM, "m1")
    result = again.load_or_create()
    assert result.status == "needs_rebuild" and again.ntotal == 0

    fetched = []
    def fetch(ids):
        fetched.extend(ids)
        return vecs[[i - 10 for i in ids]]
    report = again.reconcile(set(range(10, 16)), fetch)
    assert report.rebuilt and report.added == 6 and again.ids() == set(range(10, 16))
    assert FaissStore(tmp_path, DIM, "m1").load_or_create().status == "loaded"   # rebuilt file was saved


def test_embedding_model_change_forces_rebuild(tmp_path):
    store = new_store(tmp_path, "model-a")
    store.add(np.arange(3), unit_vectors(3))
    store.save()
    other = FaissStore(tmp_path, DIM, "model-b")
    result = other.load_or_create()
    assert result.status == "needs_rebuild" and "embedding model changed" in result.reason


def test_reconcile_adds_missing_and_removes_extra(tmp_path):
    vecs = unit_vectors(10)
    store = new_store(tmp_path)
    store.add(np.array([1, 2, 3, 98, 99]), np.vstack([vecs[:3], vecs[8:10]]))
    store.save()
    expected = {1, 2, 3, 4, 5}
    report = store.reconcile(expected, lambda ids: vecs[[i for i in ids]])
    assert (report.missing, report.extra, report.added, report.removed) == (2, 2, 2, 2)
    assert store.ids() == expected
    again = FaissStore(tmp_path, DIM, "m1")
    again.load_or_create()
    assert again.ids() == expected                       # repaired state was persisted
    assert again.reconcile(expected, lambda ids: vecs[ids]).changed is False


def test_reconcile_creates_files_for_empty_new_index(tmp_path):
    store = new_store(tmp_path)
    store.reconcile(set(), lambda ids: np.zeros((0, DIM), "float32"))
    assert (tmp_path / "index.faiss").exists()
