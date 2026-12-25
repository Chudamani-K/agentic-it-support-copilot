from __future__ import annotations

import pytest

from envs import Env


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)
