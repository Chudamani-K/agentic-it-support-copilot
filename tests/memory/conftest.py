import pytest

from memory_helpers import MemoryWorld
from agent_helpers import FakeSearch


@pytest.fixture
def mem_world(tmp_path):
    made = []

    def make(llm, search="default", **kw):
        w = MemoryWorld(tmp_path, llm, FakeSearch() if search == "default" else search, **kw)
        made.append(w)
        return w

    yield make
    for w in made:
        try:
            w.memory.close()
        except Exception:
            pass
