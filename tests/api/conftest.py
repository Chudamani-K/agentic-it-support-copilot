import pytest

from api_helpers import ApiWorld


@pytest.fixture
def api(tmp_path):
    """An API over the standard five-document corpus (vpn/mfa internal 'all', hr internal 'hr', runbook confidential 'it',
    notice public) and a scripted LLM for a normal VPN question."""
    world = ApiWorld(tmp_path / "main")
    yield world
    world.close()


@pytest.fixture
def make_api(tmp_path):
    """Build further worlds with other scripts or settings: make_api(llm, load_corpus=False, max_upload_mb=1, ...)."""
    worlds = []

    def make(llm=None, **kw):
        w = ApiWorld(tmp_path / f"w{len(worlds)}", llm, **kw)
        worlds.append(w)
        return w

    yield make
    for w in worlds:
        w.close()
