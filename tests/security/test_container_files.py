"""Static checks of the Docker files. THEY ARE NOT A BUILD: the machine these were written on has no Docker, so the image has
never been built and the containers never started. What is checked here is what can be checked without it:
no secret can be baked in, nothing runs as root, ports are published on the host's loopback only, the UI gets no keys, and the
commands match what the scripts accept."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from copilot.config import PROJECT_ROOT

ROOT = PROJECT_ROOT
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
yaml = pytest.importorskip("yaml")
COMPOSE = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))


def instructions() -> list[tuple[str, str]]:
    """(INSTRUCTION, arguments) with line continuations joined and comments dropped."""
    joined = re.sub(r"\\\s*\n", " ", DOCKERFILE)
    out = []
    for line in joined.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            keyword, _, rest = line.partition(" ")
            out.append((keyword.upper(), rest.strip()))
    return out


def test_the_image_is_pinned_to_a_minor_version_and_runs_as_an_unprivileged_user():
    ins = instructions()
    assert ins[0][0] == "FROM" and re.fullmatch(r"python:3\.12(\.\d+)?-slim", ins[0][1]), ins[0]
    users = [(i, a) for i, (k, a) in enumerate(ins) if k == "USER"]
    assert users and users[-1][1] not in ("root", "0") and not users[-1][1].startswith("root")
    last_user_index = users[-1][0]
    assert [k for k, _ in ins].index("CMD") > last_user_index                       # the process starts after the switch away from root
    assert any(k == "RUN" and "useradd" in a and "--uid 10001" in a for k, a in ins)


def test_nothing_secret_can_be_copied_or_set_in_the_image():
    for keyword, args in instructions():
        assert keyword not in ("ADD",), "ADD can fetch URLs and unpack archives: use COPY"
        if keyword == "COPY":
            assert not re.search(r"\.env|demo_users|\bdata\b|\.venv|\.git\b", args.split("--chown")[0]), args
            assert args.split()[0] != ".", "copy only what the image needs, never the whole context"
        if keyword in ("ENV", "ARG"):
            assert not re.search(r"(KEY|TOKEN|SECRET|PASSWORD)\s*=\s*\S", args, re.I), f"a secret value in {keyword} {args.split('=')[0]}"
    assert not re.search(r"AIza|tvly-|itc_|hf_[A-Za-z0-9]{20}", DOCKERFILE)
    assert "curl" not in DOCKERFILE and "wget" not in DOCKERFILE and "| sh" not in DOCKERFILE and "|sh" not in DOCKERFILE


def test_the_models_are_baked_in_and_the_runtime_does_not_go_to_the_network_for_them():
    ins = instructions()
    run = " ".join(a for k, a in ins if k == "RUN")
    assert "all-MiniLM-L6-v2" in run and "ms-marco-MiniLM-L-6-v2" in run
    env = " ".join(a for k, a in ins if k == "ENV")
    assert "HF_HUB_OFFLINE=1" in env
    from copilot.config import Settings
    defaults = Settings(_env_file=None)
    assert defaults.embedding_model.split("/")[-1] in run and defaults.reranker_model.split("/")[-1] in run   # the baked models are the configured ones


def test_pip_installs_only_from_pypi_and_the_pytorch_cpu_index():
    for keyword, args in instructions():
        if keyword == "RUN" and "pip install" in args:
            assert "--trusted-host" not in args and "http://" not in args
            for m in re.finditer(r"--(?:extra-)?index-url\s+(\S+)", args):
                assert m.group(1) == "https://download.pytorch.org/whl/cpu", m.group(1)


def test_the_container_files_ship_what_the_scripts_need_and_nothing_else():
    copied = [a for k, a in instructions() if k == "COPY"]
    assert any(a.startswith("pyproject.toml") for a in copied) and any(a.startswith("src ") for a in copied)
    assert any(a.startswith("scripts ") for a in copied) and any(a.startswith("sample_docs ") for a in copied)
    assert not any(a.startswith(("tests", "docs", ".")) for a in copied)


# ---------------------------------------------------------------------------------------------------------- compose.yaml
def test_every_published_port_is_bound_to_the_hosts_loopback():
    for name, service in COMPOSE["services"].items():
        for port in service.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{name} publishes {port} beyond the host's loopback"
    assert {str(p) for s in COMPOSE["services"].values() for p in s.get("ports", [])} == {"127.0.0.1:8000:8000", "127.0.0.1:8501:8501"}


def test_the_ui_container_holds_no_keys_and_the_api_container_gets_them_only_from_the_env_file():
    api, ui = COMPOSE["services"]["api"], COMPOSE["services"]["ui"]
    assert "env_file" not in ui
    assert all(not re.search(r"KEY|TOKEN|SECRET|PASSWORD", k, re.I) for k in (ui.get("environment") or {}))
    env_file = api["env_file"]
    assert env_file == [{"path": ".env", "required": False}]
    assert not any(re.search(r"KEY|TOKEN|SECRET|PASSWORD", str(e), re.I) and "=" in str(e) for e in (api.get("environment") or []))


def test_the_containers_are_not_privileged_and_do_not_share_the_host():
    for name, service in COMPOSE["services"].items():
        assert not service.get("privileged") and service.get("network_mode") not in ("host",) and not service.get("pid")
        assert service.get("cap_drop") == ["ALL"] and "no-new-privileges:true" in service.get("security_opt", [])
        for volume in service.get("volumes", []):
            assert "docker.sock" not in volume and not str(volume).startswith(("/:", "/ ", "~", ".:", "./:", "C:", "c:")), (name, volume)


def test_the_data_lives_in_a_named_volume_and_the_ui_waits_for_a_healthy_api():
    api, ui = COMPOSE["services"]["api"], COMPOSE["services"]["ui"]
    assert api["volumes"] == ["copilot-data:/app/data"] and "copilot-data" in COMPOSE["volumes"]
    assert ui["depends_on"]["api"]["condition"] == "service_healthy"
    assert "/health" in " ".join(api["healthcheck"]["test"]) and "volumes" not in ui


def test_the_commands_use_options_the_scripts_really_have_and_a_single_worker():
    api_script = (ROOT / "scripts" / "run_api.py").read_text(encoding="utf-8")
    ui_script = (ROOT / "scripts" / "run_ui.py").read_text(encoding="utf-8")
    api_cmd, ui_cmd = COMPOSE["services"]["api"]["command"], COMPOSE["services"]["ui"]["command"]
    assert api_cmd[:2] == ["python", "scripts/run_api.py"] and ui_cmd[:2] == ["python", "scripts/run_ui.py"]
    for flag in (a for a in api_cmd if a.startswith("--")):
        assert f'"{flag}"' in api_script, flag
    for flag in (a for a in ui_cmd if a.startswith("--")):
        assert f'"{flag}"' in ui_script, flag
    assert "--allow-network" in api_cmd and "--allow-network" in ui_cmd                      # listening on 0.0.0.0 inside the container
    assert ui_cmd[ui_cmd.index("--api-url") + 1] == "http://api:8000" == COMPOSE["services"]["ui"]["environment"]["COPILOT_API_URL"]
    assert "workers" not in " ".join(api_cmd)                                               # one worker: the index and the lock live in one process


def test_the_dockerfile_default_command_is_the_api_and_matches_compose():
    cmd = [a for k, a in instructions() if k == "CMD"][0]
    assert 'scripts/run_api.py' in cmd and '"--allow-network"' in cmd
    exposed = " ".join(a for k, a in instructions() if k == "EXPOSE").split()
    assert exposed == ["8000", "8501"]


def test_the_image_tag_matches_the_project_version():
    version = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M).group(1)
    for service in COMPOSE["services"].values():
        assert service["image"] == f"it-support-copilot:{version}"
