import pytest

from envs import Env
from rhelpers import Stack, load


@pytest.fixture
def stack(tmp_path):
    env = Env(tmp_path, dense_top_k=5, bm25_top_k=5)
    ids = load(env)
    s = Stack(env)
    s.doc_ids = ids
    return s
