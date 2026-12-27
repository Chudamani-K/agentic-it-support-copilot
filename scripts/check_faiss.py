r"""Environment check only (not application code): does faiss-cpu work here?

Run inside the project's virtual environment:
    python scripts/check_faiss.py
It builds IndexIDMap2(IndexFlatIP(384)), adds vectors with custom int64 IDs,
searches, removes IDs, and round-trips serialize_index/deserialize_index and a
file write/read via Python I/O (the same approach `faiss_store.py` uses to save the index).
"""
import sys
import tempfile
from pathlib import Path

import numpy as np


def main() -> int:
    import faiss

    print(f"python  : {sys.version.split()[0]}")
    print(f"numpy   : {np.__version__}")
    print(f"faiss   : {getattr(faiss, '__version__', 'unknown')}")

    dim, n = 384, 50
    rng = np.random.default_rng(0)
    vecs = rng.standard_normal((n, dim)).astype("float32")
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    ids = np.arange(1000, 1000 + n, dtype="int64")

    index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
    index.add_with_ids(vecs, ids)
    assert index.ntotal == n, "ntotal mismatch after add"

    scores, found = index.search(vecs[:3], 5)
    assert list(found[:, 0]) == [1000, 1001, 1002], "self-match should be top-1"
    assert np.allclose(scores[:, 0], 1.0, atol=1e-5), "cosine of unit vector with itself should be 1"
    print("[PASS] add_with_ids + search (exact self-match, cosine=1.0)")

    ids_in_index = faiss.vector_to_array(index.id_map)
    assert set(ids_in_index.tolist()) == set(ids.tolist())
    print("[PASS] id_map readable (needed for reconcile)")

    index.remove_ids(np.array([1000, 1001], dtype="int64"))
    assert index.ntotal == n - 2
    _, found2 = index.search(vecs[:1], 3)
    assert 1000 not in found2[0], "removed id still returned"
    print("[PASS] remove_ids")

    blob = faiss.serialize_index(index)
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "index.faiss.tmp"
        with open(f, "wb") as fh:
            fh.write(blob.tobytes())
            fh.flush()
        final = Path(tmp) / "index.faiss"
        f.replace(final)
        data = np.frombuffer(final.read_bytes(), dtype="uint8")
    restored = faiss.deserialize_index(data)
    assert restored.ntotal == index.ntotal
    s2, f2 = restored.search(vecs[5:6], 3)
    s1, f1 = index.search(vecs[5:6], 3)
    assert list(f1[0]) == list(f2[0]), "results differ after round trip"
    print("[PASS] serialize_index -> file -> deserialize_index round trip")

    print("\nRESULT: faiss-cpu works for the planned design")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        sys.exit(1)
