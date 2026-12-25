"""scripts/run_answer_eval.py: the offline modes work without models or a key, and a missing key stops the run before any model loads."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from copilot.config import Settings

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "run_answer_eval.py"


def run_script(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, timeout=120, cwd=ROOT)


def load_script():
    spec = importlib.util.spec_from_file_location("run_answer_eval_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_validate_only_checks_the_dataset_without_models_or_network():
    out = run_script("--validate-only")
    assert out.returncode == 0, out.stderr
    assert "41 cases, valid against the sample corpus; 36 selected, 5 skipped" in out.stdout


def test_plan_prints_the_priority_order_and_the_skipped_cases():
    out = run_script("--plan")
    assert out.returncode == 0, out.stderr
    lines = [line for line in out.stdout.splitlines() if line.strip()]
    first = next(i for i, line in enumerate(lines) if "a001" in line)
    assert "credential_refusal" in lines[first] and "acl_restricted" in lines[first + 6]
    assert any("skipped a037: optional" in line for line in lines)
    only = run_script("--plan", "--categories", "unanswerable")
    assert "4 selected" in only.stdout and "a013" in only.stdout and "a001 " not in only.stdout


def test_plan_with_optional_cases_and_unknown_category():
    both = run_script("--plan", "--include-optional", "--web-search")
    assert "41 selected" in both.stdout
    bad = run_script("--plan", "--categories", "nonsense")
    assert bad.returncode == 3 and "unknown category" in bad.stdout


@pytest.mark.parametrize("args,fragment", [(["--limit", "0"], "--limit"), (["--resume"], "--resume needs --run-id"),
                                           (["--run-id", "bad id!"], "--run-id")])
def test_bad_arguments_are_refused(args, fragment):
    out = run_script(*args)
    assert out.returncode == 2 and fragment in out.stderr


def test_without_a_key_the_script_stops_before_loading_any_model(monkeypatch, capsys):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    module = load_script()
    monkeypatch.setattr(module, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(sys, "argv", ["run_answer_eval.py", "--limit", "1"])
    assert module.main() == 3
    assert "GEMINI_API_KEY is not set" in capsys.readouterr().out


def test_the_model_flag_overrides_the_configured_model_and_is_the_recorded_label(monkeypatch, capsys):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    module = load_script()
    seen = {}

    def fake_run_live(settings, embedder, reranker, llm, search, **kw):
        seen["label"], seen["model"] = kw["model_label"], settings.gemini_model
        raise ValueError("stop here")

    monkeypatch.setattr(module, "run_live", fake_run_live)
    # a key is present for this one test (a dummy value, never used for a call)
    monkeypatch.setattr(module, "get_settings",
                        lambda: Settings(_env_file=None, gemini_api_key="dummy-not-a-real-key"))
    from copilot.ingestion import embeddings
    from copilot.retrieval import rerank
    monkeypatch.setattr(embeddings, "Embedder", lambda *a, **k: SimpleEmbedder())
    monkeypatch.setattr(rerank, "CrossEncoderReranker", lambda *a, **k: SimpleReranker())
    monkeypatch.setattr(sys, "argv", ["run_answer_eval.py", "--model", "my-test-model", "--limit", "1"])
    assert module.main() == 3
    assert seen == {"label": "my-test-model", "model": "my-test-model"}
    assert "dummy-not-a-real-key" not in capsys.readouterr().out


class SimpleEmbedder:
    model_name, dim = "simple", 4


class SimpleReranker:
    model_name = "simple-rr"

    def score(self, query, texts):
        return [0.0 for _ in texts]
