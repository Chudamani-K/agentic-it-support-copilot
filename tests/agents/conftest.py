import pytest

from agent_helpers import AgentWorld, FakeSearch, ScriptedLLM


@pytest.fixture
def world_factory(tmp_path):
    def make(llm=None, search="default", **kw):
        llm = llm or ScriptedLLM()
        search = FakeSearch() if search == "default" else search
        return AgentWorld(tmp_path, llm, search, **kw)
    return make
