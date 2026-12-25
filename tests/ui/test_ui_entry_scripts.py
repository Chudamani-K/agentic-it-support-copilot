"""scripts/run_ui.py builds the Streamlit command line: loopback only, headless, no usage statistics, upload limit and API address
taken from the UI configuration. (The subprocess is replaced by a recorder; nothing is started.)"""
import importlib.util
import pathlib
import sys

import pytest

SCRIPT = pathlib.Path("scripts/run_ui.py")


@pytest.fixture
def run_ui(monkeypatch):
    spec = importlib.util.spec_from_file_location("run_ui_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []
    monkeypatch.setattr(module.subprocess, "call", lambda cmd, env=None, cwd=None: calls.append((cmd, env, cwd)) or 0)
    for name in ("COPILOT_API_URL", "COPILOT_UI_MAX_UPLOAD_MB"):
        monkeypatch.delenv(name, raising=False)

    def go(*argv):
        monkeypatch.setattr(sys, "argv", ["run_ui.py", *argv])
        return module.main(), calls

    return go


def option(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_defaults_are_loopback_port_8501_and_the_default_api(run_ui):
    code, calls = run_ui()
    cmd, env, cwd = calls[0]
    assert code == 0 and cmd[1:4] == ["-m", "streamlit", "run"] and cmd[4].endswith("streamlit_app.py")
    assert option(cmd, "--server.address") == "127.0.0.1" and option(cmd, "--server.port") == "8501"
    assert option(cmd, "--browser.gatherUsageStats") == "false" and option(cmd, "--server.fileWatcherType") == "none"
    assert option(cmd, "--server.maxUploadSize") == "20" and option(cmd, "--server.headless") == "false"
    assert env["COPILOT_API_URL"] == "http://127.0.0.1:8000"


def test_no_browser_means_headless_and_the_api_url_and_port_can_be_chosen(run_ui):
    code, calls = run_ui("--no-browser", "--port", "8600", "--api-url", "http://localhost:9000/")
    cmd, env, _ = calls[0]
    assert option(cmd, "--server.headless") == "true" and option(cmd, "--server.port") == "8600"
    assert env["COPILOT_API_URL"] == "http://localhost:9000"


def test_the_upload_limit_follows_the_ui_setting(run_ui, monkeypatch):
    monkeypatch.setenv("COPILOT_UI_MAX_UPLOAD_MB", "5")
    code, calls = run_ui()
    assert option(calls[0][0], "--server.maxUploadSize") == "5"


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.20", "myhost.example"])
def test_a_network_host_is_refused_unless_explicitly_allowed(run_ui, host, capsys):
    code, calls = run_ui("--host", host)
    assert code == 2 and calls == [] and "Refusing to listen" in capsys.readouterr().err
    code, calls = run_ui("--host", host, "--allow-network")
    assert code == 0 and option(calls[0][0], "--server.address") == host


@pytest.mark.parametrize("url", ["ftp://x", "http://user:pw@h:8000", "http://h:8000/api", "not a url"])
def test_a_bad_api_url_is_refused_before_anything_starts(run_ui, url, capsys):
    code, calls = run_ui("--api-url", url)
    assert code == 2 and calls == [] and capsys.readouterr().err.strip()


def test_the_streamlit_entry_script_only_extends_the_path_and_calls_main():
    source = pathlib.Path("scripts/streamlit_app.py").read_text(encoding="utf-8")
    assert "from copilot.ui.app import main" in source and source.rstrip().endswith("main()")
    assert "environ" not in source and "open(" not in source
