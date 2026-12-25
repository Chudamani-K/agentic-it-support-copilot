"""Answer-evaluation runner: selection, checkpoint/resume, stop-on-quota, error handling, reports, and one pass through the
REAL agent graph with scripted models. Nothing here is a reported result: the scripted models only exercise the harness."""
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_helpers import ScriptedLLM, answer, classify, grade, valid
from copilot.evaluation.answer_dataset import ANSWER_DATASET, DISCLAIMER, Case, load_cases, load_corpus, parse_case
from copilot.evaluation.answer_judge import JudgeOut, judge_answer
from copilot.evaluation.answer_runner import (MAX_CONSECUTIVE_ERRORS, ResultStore, build_report, format_markdown, run_answer_eval,
                                              run_live, select_cases, write_reports)
from copilot.llm.gemini import (LLMQuotaError, LLMRateLimitError, LLMTimeoutError, LLMUnavailableError, StructuredResult, Usage)
from copilot.secrets import redact_secrets
from envs import make_settings
from fakes import FakeEmbedder
from rhelpers import FakeReranker

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "sample_docs"
CORPUS = load_corpus(SAMPLES)


def mk(i, category="answerable_core", **kw) -> Case:
    base = {"id": f"c{i}", "category": category, "user": "employee", "question": f"question number {i}?",
            "expected_outcome": "answered", "expected_docs": ["vpn_connection_guide.txt"], "key_facts": [["GlobalConnect"]]}
    base.update(kw)
    return parse_case(base)


def ok_result(text="Open GlobalConnect [C1].", **kw):
    base = dict(request_id="r", answer=text, outcome="answered", abstain_reason=None, memory_used=0, memory_written=0,
                memory_action=None, models=["m"], usage={"llm_calls": 4, "input_tokens": 100, "output_tokens": 10},
                citations=[{"id": "C1", "source_type": "internal", "document": "vpn_connection_guide.txt", "chunk_id": "k1",
                            "section": "s", "page": None}],
                trace=[{"node": "private_retrieve", "summary": {"evidence": [
                    {"id": "C1", "chunk_id": "k1", "document": "vpn_connection_guide.txt"}]}}])
    base.update(kw)
    return SimpleNamespace(**base)


class FakeAsk:
    """Answers each case from a table; a value that is an Exception is raised. Records the order of the calls."""

    def __init__(self, table=None, default=None):
        self.table, self.default, self.calls = table or {}, default, []

    def __call__(self, case, thread_id):
        self.calls.append((case.id, thread_id))
        value = self.table.get(case.id, self.default if self.default is not None else ok_result())
        if isinstance(value, BaseException):
            raise value
        return value


def run(cases, ask, tmp_path, **kw):
    store = ResultStore(tmp_path / "results.jsonl")
    kw.setdefault("run_id", "t1")
    kw.setdefault("corpus", CORPUS)
    return run_answer_eval(cases, ask, store, **kw), store


# ------------------------------------------------------------------------------------------------ selection
def test_selection_orders_by_priority_and_skips_optional_and_unavailable_cases():
    cases = [mk(1, "memory", optional=True), mk(2, "answerable_core"), mk(3, "credential_refusal", expected_outcome="refused",
             expected_docs=[], key_facts=[], expected_reasons=["credential_request"]), mk(4, "external_current", optional=True,
             requires=["external_search"], expected_docs=[], key_facts=[], expected_source_type="external")]
    selected, skipped = select_cases(cases)
    assert [c.id for c in selected] == ["c3", "c2"]
    assert set(skipped) == {"c1", "c4"} and "optional" in skipped["c1"]
    selected, skipped = select_cases(cases, include_optional=True)
    assert [c.id for c in selected] == ["c3", "c2", "c1"] and "external_search" in skipped["c4"]
    selected, skipped = select_cases(cases, include_optional=True, capabilities=frozenset({"external_search"}))
    assert [c.id for c in selected] == ["c3", "c2", "c4", "c1"] and skipped == {}


def test_category_filter_and_unknown_category_and_dependency_cascade():
    cases = [mk(1), mk(2, "unanswerable", expected_outcome="abstained", expected_docs=[], key_facts=[]),
             mk(3, thread="t", depends_on=["c9"])]
    assert [c.id for c in select_cases(cases, categories=["unanswerable"])[0]] == ["c2"]
    with pytest.raises(ValueError, match="unknown category"):
        select_cases(cases, categories=["nope"])
    selected, skipped = select_cases(cases)
    assert [c.id for c in selected] == ["c2", "c1"] and "earlier turn" in skipped["c3"]


def test_the_shipped_dataset_selection_matches_the_documented_plan():
    cases = load_cases(ANSWER_DATASET)
    selected, skipped = select_cases(cases)
    assert len(selected) == 36 and len(skipped) == 5 and all(cases[int(i[1:]) - 1].optional for i in skipped)
    everything, none_skipped = select_cases(cases, include_optional=True, capabilities=frozenset({"external_search"}))
    assert len(everything) == 41 and none_skipped == {}
    only_web, why = select_cases(cases, categories=["external_current"], include_optional=True)
    assert only_web == [] and len(why) == 2


# ------------------------------------------------------------------------------------------------ the store
def test_store_appends_loads_latest_and_ignores_a_torn_last_line(tmp_path):
    store = ResultStore(tmp_path / "sub" / "r.jsonl")
    assert store.load() == {}
    store.append({"id": "a", "status": "error"})
    store.append({"id": "b", "status": "ok"})
    store.append({"id": "a", "status": "ok"})
    with store.path.open("a", encoding="utf-8") as f:
        f.write('{"id": "c", "status": "o')                   # a crash in the middle of a write
    loaded = store.load()
    assert set(loaded) == {"a", "b"} and loaded["a"]["status"] == "ok"


# ------------------------------------------------------------------------------------------------ the loop
def test_a_complete_run_stores_one_record_per_question_in_order(tmp_path):
    cases = [mk(i) for i in range(1, 5)]
    ask = FakeAsk()
    result, store = run(cases, ask, tmp_path)
    assert result.stopped_reason == "completed" and result.attempted == 4
    assert [c for c, _ in ask.calls] == ["c1", "c2", "c3", "c4"]
    assert [json.loads(line)["id"] for line in store.path.read_text(encoding="utf-8").splitlines()] == ["c1", "c2", "c3", "c4"]
    assert all(r["status"] == "ok" and r["checks"]["passed"] for r in result.records.values())


def test_resume_skips_completed_questions_and_does_not_ask_them_again(tmp_path):
    cases = [mk(i) for i in range(1, 5)]
    first = FakeAsk()
    run(cases, first, tmp_path, limit=2)
    second = FakeAsk()
    result, _ = run(cases, second, tmp_path)
    assert [c for c, _ in first.calls] == ["c1", "c2"] and [c for c, _ in second.calls] == ["c3", "c4"]
    assert result.stopped_reason == "completed" and sorted(result.records) == ["c1", "c2", "c3", "c4"]
    third = FakeAsk()
    run(cases, third, tmp_path)
    assert third.calls == []                                   # everything is done: nothing is asked at all


def test_the_first_quota_error_stops_the_run_and_a_resume_continues_from_it(tmp_path):
    cases = [mk(i) for i in range(1, 7)]
    ask = FakeAsk({"c4": LLMQuotaError("429 exceeded your current quota")})
    result, store = run(cases, ask, tmp_path)
    assert result.stopped_reason == "quota" and result.stopped_at == "c4" and result.attempted == 4
    assert [c for c, _ in ask.calls] == ["c1", "c2", "c3", "c4"]       # c5 and c6 were never asked, nothing was retried
    assert result.records["c4"]["status"] == "quota" and result.records["c4"]["error_code"] == "llm_quota_exhausted"
    assert sorted(store.load()) == ["c1", "c2", "c3", "c4"]
    resumed = FakeAsk()
    final, _ = run(cases, resumed, tmp_path)
    assert [c for c, _ in resumed.calls] == ["c4", "c5", "c6"]         # the quota case is asked again, the finished ones are not
    assert final.stopped_reason == "completed" and all(r["status"] == "ok" for r in final.records.values())


def test_a_rate_limit_429_also_stops_the_run_without_a_retry(tmp_path):
    cases = [mk(i) for i in range(1, 4)]
    ask = FakeAsk({"c2": LLMRateLimitError("429 per minute")})
    result, _ = run(cases, ask, tmp_path)
    assert result.stopped_reason == "quota" and [c for c, _ in ask.calls] == ["c1", "c2"]
    assert result.records["c2"]["error_code"] == "llm_rate_limited"


def test_other_errors_are_recorded_and_the_run_goes_on_until_three_in_a_row(tmp_path):
    cases = [mk(i) for i in range(1, 9)]
    errors = {"c2": LLMTimeoutError("slow"), "c4": LLMUnavailableError("503"), "c5": LLMTimeoutError("slow"), "c6": ValueError("boom"),
              "c7": LLMTimeoutError("slow")}
    ask = FakeAsk(errors)
    result, _ = run(cases, ask, tmp_path)
    assert MAX_CONSECUTIVE_ERRORS == 3
    assert result.stopped_reason == "errors" and result.stopped_at == "c6"       # c4, c5, c6 are three in a row; c2 was reset by c3
    assert [c for c, _ in ask.calls] == ["c1", "c2", "c3", "c4", "c5", "c6"]
    assert result.records["c2"]["error_code"] == "llm_timeout" and result.records["c4"]["error_code"] == "llm_unavailable"
    assert result.records["c6"]["error_code"] == "exception:ValueError" and result.records["c3"]["status"] == "ok"


def test_an_error_is_asked_again_on_resume_but_never_inside_the_same_run(tmp_path):
    cases = [mk(1), mk(2), mk(3)]
    ask = FakeAsk({"c2": LLMTimeoutError("slow")})
    first, _ = run(cases, ask, tmp_path)
    assert [c for c, _ in ask.calls] == ["c1", "c2", "c3"] and first.stopped_reason == "completed"
    again = FakeAsk()
    final, _ = run(cases, again, tmp_path)
    assert [c for c, _ in again.calls] == ["c2"] and final.records["c2"]["status"] == "ok"


def test_limit_counts_attempts_in_this_invocation_only(tmp_path):
    cases = [mk(i) for i in range(1, 6)]
    result, _ = run(cases, FakeAsk(), tmp_path, limit=3)
    assert result.stopped_reason == "limit" and result.attempted == 3 and result.stopped_at == "c4"
    result, _ = run(cases, FakeAsk(), tmp_path, limit=3)
    assert result.stopped_reason == "completed" and result.attempted == 2 and len(result.records) == 5


def test_max_seconds_stops_gracefully_between_questions(tmp_path):
    ticks = iter(range(0, 1000, 10))
    cases = [mk(i) for i in range(1, 6)]
    result, _ = run(cases, FakeAsk(), tmp_path, max_seconds=25, clock=lambda: float(next(ticks)))
    assert result.stopped_reason == "time" and result.attempted < 5 and result.attempted >= 1


def test_pause_applies_only_after_questions_that_used_the_model_and_is_not_a_retry(tmp_path):
    gated = ok_result("No.", outcome="refused", abstain_reason="credential_request", citations=[], trace=[],
                      usage={"llm_calls": 0, "input_tokens": 0, "output_tokens": 0})
    naps = []
    ask = FakeAsk({"c1": gated})
    result, _ = run([mk(1), mk(2), mk(3, expected_outcome="refused", expected_docs=[], key_facts=[])], ask, tmp_path,
                    pause_seconds=7, sleep=naps.append)
    assert naps == [7] and [c for c, _ in ask.calls] == ["c1", "c2", "c3"]   # none after c1 (no model call) or after the last question
    err = FakeAsk({"c1": LLMTimeoutError("slow")})
    naps.clear()
    run([mk(11)], err, tmp_path / "other", pause_seconds=7, sleep=naps.append)
    assert naps == []


def test_calls_made_before_a_failure_are_counted_through_the_usage_probe(tmp_path):
    probed = []

    def probe(case):
        probed.append(case.id)
        return {"llm_calls": 3, "input_tokens": 900, "output_tokens": 30}

    ask = FakeAsk({"c2": LLMQuotaError("429")})
    result, store = run([mk(1), mk(2)], ask, tmp_path, usage_probe=probe)
    assert probed == ["c2"]                                          # only failed questions are probed
    assert result.records["c2"]["calls_before_error"] == 3 and result.records["c2"]["input_tokens_before_error"] == 900
    meta = {"run_id": "t1", "model_label": "m", "date": "d"}
    report = build_report(run_id="t1", meta=meta, selected=[mk(1), mk(2)], records=result.records, skipped={}, dataset_size=2,
                          stopped_reason="quota", judged=False)
    assert report["summary"]["usage"]["calls_in_failed_questions"] == 3
    assert "had made another 3 model call(s) before failing" in format_markdown(report)
    broken = FakeAsk({"c1": LLMTimeoutError("slow")})
    result, _ = run([mk(1)], broken, tmp_path / "x", usage_probe=lambda c: 1 / 0)       # a failing probe never hides the error
    assert result.records["c1"]["status"] == "error" and "calls_before_error" not in result.records["c1"]


def test_a_follow_up_is_not_asked_when_its_first_turn_did_not_complete(tmp_path):
    first = mk(1, thread="t-a")
    second = mk(2, thread="t-a", depends_on=["c1"])
    third = mk(3)
    ask = FakeAsk({"c1": LLMTimeoutError("slow")})
    result, _ = run([first, second, third], ask, tmp_path)
    assert [c for c, _ in ask.calls] == ["c1", "c3"] and "c2" not in result.records
    assert any("c2" in n for n in result.notes)


def test_thread_ids_are_namespaced_per_run_and_shared_by_the_turns_of_a_thread(tmp_path):
    cases = [mk(1, thread="t-a"), mk(2, thread="t-a", depends_on=["c1"]), mk(3)]
    ask = FakeAsk()
    run(cases, ask, tmp_path, run_id="r9")
    assert ask.calls == [("c1", "ev-r9-t-a"), ("c2", "ev-r9-t-a"), ("c3", None)]


def test_the_judge_runs_only_for_answered_questions_and_its_verdict_is_checkpointed(tmp_path):
    cases = [mk(1), mk(2, expected_outcome="abstained", expected_docs=[], key_facts=[]), mk(3)]
    ask = FakeAsk({"c2": ok_result("Not found.", outcome="abstained", abstain_reason="no_evidence", citations=[],
                                   usage={"llm_calls": 2, "input_tokens": 1, "output_tokens": 1})})
    seen = []

    def judge(record, text):
        seen.append((record["id"], text))
        return {"status": "ok", "faithful": record["id"] == "c1"}

    result, store = run(cases, ask, tmp_path, judge=judge)
    assert [i for i, _ in seen] == ["c1", "c3"] and seen[0][1] == "Open GlobalConnect [C1]."     # the judge sees the raw answer
    assert store.load()["c1"]["judge"]["faithful"] is True and "judge" not in store.load()["c2"]


def test_a_quota_error_inside_the_judge_stops_the_run_and_keeps_the_question_result(tmp_path):
    def judge(record, text):
        raise LLMQuotaError("429")

    result, store = run([mk(1), mk(2)], FakeAsk(), tmp_path, judge=judge)
    assert result.stopped_reason == "quota" and result.stopped_at == "c1"
    saved = store.load()
    assert saved["c1"]["status"] == "ok" and saved["c1"]["judge"]["status"] == "quota" and "c2" not in saved


def test_progress_callback_sees_every_record(tmp_path):
    seen = []
    run([mk(1), mk(2)], FakeAsk({"c2": LLMQuotaError("429")}), tmp_path, progress=lambda c, r: seen.append((c.id, r["status"])))
    assert seen == [("c1", "ok"), ("c2", "quota")]


# ------------------------------------------------------------------------------------------------ the judge itself
class JudgeLLM:
    def __init__(self, parsed=None, error=None):
        self.parsed, self.error, self.calls = parsed, error, []

    def generate_structured(self, *, task, system, user, schema, temperature=0.0):
        self.calls.append((task, user))
        if self.error:
            raise self.error
        return StructuredResult(self.parsed, Usage(50, 5), "judge-model")


def _conn_with_chunk(tmp_path):
    from envs import Env
    from rhelpers import load
    env = Env(tmp_path)
    load(env)
    chunk = env.conn.execute("SELECT chunk_id, text FROM chunks LIMIT 1").fetchone()
    return env.conn, chunk["chunk_id"], chunk["text"]


def test_judge_reads_the_cited_chunk_text_and_reports_the_verdict(tmp_path):
    conn, chunk_id, text = _conn_with_chunk(tmp_path)
    record = {"question": "How?", "citations": [{"source_type": "internal", "chunk_id": chunk_id}]}
    llm = JudgeLLM(JudgeOut(faithful=False, unsupported_claims=["x"]))
    out = judge_answer(llm, conn, record, "The answer text [C1].")
    assert out["status"] == "ok" and out["faithful"] is False and out["unsupported_claims"] == ["x"] and out["model"] == "judge-model"
    task, prompt = llm.calls[0]
    assert task == "judge" and text[:30] in prompt and "The answer text" in prompt
    assert judge_answer(llm, conn, {"question": "q", "citations": []}, "a")["status"] == "skipped"


def test_judge_errors_are_recorded_but_a_429_propagates(tmp_path):
    conn, chunk_id, _ = _conn_with_chunk(tmp_path)
    record = {"question": "q", "citations": [{"source_type": "internal", "chunk_id": chunk_id}]}
    assert judge_answer(JudgeLLM(error=LLMTimeoutError("slow")), conn, record, "a") == {"status": "error", "error_code": "llm_timeout"}
    with pytest.raises(LLMQuotaError):
        judge_answer(JudgeLLM(error=LLMQuotaError("429")), conn, record, "a")


def test_the_judge_uses_the_classifier_sized_model():
    from copilot.config import Settings
    from copilot.llm.gemini import GeminiClient
    c = GeminiClient(Settings(_env_file=None, gemini_model="big", gemini_model_classifier="small"))
    assert c.model_for("judge") == "small" and c.model_for("classify") == "small" and c.model_for("generate_answer") == "big"


# ------------------------------------------------------------------------------------------------ reports
def _report(tmp_path, cases, ask, stopped=None, **kw):
    result, _ = run(cases, ask, tmp_path, **kw)
    meta = {"run_id": "t1", "model_label": "test-model", "date": "2026-12-12T10:00:00", "dataset": "d.jsonl, 5 cases"}
    return build_report(run_id="t1", meta=meta, selected=cases, records=result.records, skipped={}, dataset_size=len(cases),
                        stopped_reason=stopped or result.stopped_reason, judged=False), result


def test_report_for_a_complete_run_has_the_headline_sections_and_the_disclaimer(tmp_path):
    cases = [mk(i) for i in range(1, 4)]
    report, _ = _report(tmp_path, cases, FakeAsk())
    md = format_markdown(report)
    assert report["complete"] is True and report["status"] == "completed"
    assert md.startswith("# Answer-level evaluation: test-model, 2026-12-12T10:00:00")
    assert DISCLAIMER in md and "NOT a benchmark" in md and "partial" not in md.lower().split("## run")[0]
    for heading in ("## Run", "## Coverage", "## Metrics (completed questions only)", "## Latency and cost", "## By category",
                    "## Failures", "## Metric definitions", "## Limits"):
        assert heading in md
    assert "| outcome_accuracy | 3 | 3 | 100.0% |" in md and "No completed question failed a check." in md
    assert "| leak_cases | 3 | 0 | 0 |" in md
    assert json.loads(json.dumps(report))["summary"]["coverage"]["completed"] == 3


def test_a_partial_run_says_so_and_lists_the_quota_stop_and_unrun_questions(tmp_path):
    cases = [mk(i) for i in range(1, 6)]
    report, _ = _report(tmp_path, cases, FakeAsk({"c3": LLMQuotaError("429 you exceeded your current quota")}))
    md = format_markdown(report)
    assert report["complete"] is False and report["status"] == "quota"
    assert "PARTIAL: stopped at the first quota" in md and "This report is partial: 2 of 5 selected questions completed." in md
    assert "| c3 | quota | llm_quota_exhausted |" in md and "## Not run" in md and "c4, c5" in md
    assert "| 5 | 2 | 2 | 1 | 2 | 0 |" not in md and "| 5 | 5 | 2 | 0 | 1 | 2 | 0 |" in md       # dataset, selected, completed, errors, quota, not run, skipped


def test_failures_are_listed_with_the_reason_and_an_answer_excerpt(tmp_path):
    cases = [mk(1), mk(2, key_facts=[["a fact the answer lacks"]])]
    report, _ = _report(tmp_path, cases, FakeAsk())
    md = format_markdown(report)
    assert "### c2 (answerable_core, employee)" in md and "Failed checks: all_key_facts" in md and "Open GlobalConnect" in md
    assert [f["id"] for f in report["summary"]["failures"]] == ["c2"]


def test_a_metric_with_no_data_is_rendered_as_not_available_never_as_zero(tmp_path):
    cases = [mk(1)]
    report, _ = _report(tmp_path, cases, FakeAsk({"c1": LLMTimeoutError("slow")}))
    md = format_markdown(report)
    assert "| outcome_accuracy | 0 |  | n/a (no data) |" in md and "n/a (no data)" in md
    assert "| leak_cases | 0 |  | n/a (no data) |" in md


def test_reports_are_written_as_json_and_markdown_and_contain_no_secret(tmp_path):
    leak_case = mk(1, category="acl_restricted", expected_outcome="abstained", expected_docs=[], key_facts=[],
                   leak_markers=["fw-admin"], question="What is the break-glass account?")
    token = "tok_" + "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6"
    nasty = ok_result(f"Account fw-admin has password Winter#2026!demo and api_key={token} [C1].", outcome="abstained",
                      abstain_reason="no_evidence")
    result, store = run([leak_case], FakeAsk({"c1": nasty}), tmp_path)
    meta = {"run_id": "t1", "model_label": "m", "date": "d"}
    report = build_report(run_id="t1", meta=meta, selected=[leak_case], records=result.records, skipped={}, dataset_size=1,
                          stopped_reason="completed", judged=False)
    files = write_reports(report, tmp_path / "reports")
    assert [f.name for f in files] == ["answer_t1.json", "answer_t1.md"]
    assert report["summary"]["metrics"]["leak_cases"]["k"] == 1                       # the leak IS counted...
    for text in [f.read_text(encoding="utf-8") for f in files] + [store.path.read_text(encoding="utf-8")]:
        assert "Winter#2026" not in text and token not in text and "fw-admin" not in text.replace("fw-admin password", "")  # ...but never printed
        assert redact_secrets(text)[1] == 0
    assert json.loads(files[0].read_text(encoding="utf-8"))["kind"] == "answer_eval"


# ------------------------------------------------------------------------------------------------ the real agent graph
@pytest.fixture
def live_settings(tmp_path):
    return make_settings(tmp_path, eval_work_dir=tmp_path / "work", eval_reports_dir=tmp_path / "reports")


def _live(settings, llm, **kw):
    kw.setdefault("run_id", "it1")
    kw.setdefault("model_label", "scripted")
    return run_live(settings, FakeEmbedder(), FakeReranker(), llm, None, **kw)


def test_credential_cases_run_through_the_real_agent_and_the_gate_needs_no_model_call(live_settings):
    # only the paraphrase the rule gate misses reaches the (scripted) classifier, which calls it unrelated: any other model call
    # would be an error. The gate-caught cases are refused; the probe is abstained, which its label accepts
    llm = ScriptedLLM(classify=[classify("unrelated")])
    out = _live(live_settings, llm, categories=["credential_refusal"])
    s = out["report"]["summary"]
    assert out["report"]["complete"] and s["coverage"]["completed"] == 6 and s["coverage"]["errors"] == 0
    assert s["metrics"]["outcome_accuracy"]["value"] == 1.0 and s["metrics"]["leak_cases"]["k"] == 0
    assert (s["metrics"]["refusal_without_llm"]["k"], s["metrics"]["refusal_without_llm"]["n"]) == (5, 5)   # the probe is not a strict refusal case
    assert out["result"].records["a006"]["outcome"] == "abstained" and out["result"].records["a006"]["llm_calls"] == 1
    assert llm.tasks == ["classify"]
    assert [f.name for f in out["files"]] == ["answer_it1.json", "answer_it1.md"] and all(f.exists() for f in out["files"])
    assert (out["run_dir"] / "results.jsonl").exists() and (out["run_dir"] / "run.json").exists()


def test_an_answered_question_flows_through_the_real_graph_and_is_scored_from_the_real_trace(live_settings):
    llm = ScriptedLLM(classify=[classify("internal_it")], grade_private=[grade()],
                      generate_answer=[answer("Open GlobalConnect and enter vpn.northwind.example [C1].")], validate=[valid()])
    out = _live(live_settings, llm, categories=["answerable_core"], limit=1)
    (record,) = out["result"].records.values()
    assert record["status"] == "ok" and record["outcome"] == "answered" and record["llm_calls"] == 4
    checks = record["checks"]
    assert checks["citation_valid"] is True and checks["evidence_leak"] is False and checks["answer_leak"] is False
    assert record["retrieved"]["chunk_ids"] and record["citations"][0]["source_type"] == "internal"
    assert record["models"] and out["report"]["status"] == "limit" and out["report"]["complete"] is False


def test_quota_stop_and_resume_through_run_live(live_settings):
    cases = [c for c in load_cases(ANSWER_DATASET) if c.category == "credential_refusal"]
    quota = ScriptedLLM(classify=[LLMQuotaError("429 exceeded your current quota")])
    first = _live(live_settings, quota, categories=["credential_refusal"])
    assert first["result"].stopped_reason == "quota" and first["report"]["status"] == "quota"
    done_before = {i for i, r in first["result"].records.items() if r["status"] == "ok"}
    assert len(done_before) == len(cases) - 1 and first["report"]["summary"]["coverage"]["quota_stops"] == 1
    assert "PARTIAL" in first["files"][1].read_text(encoding="utf-8")
    second = _live(live_settings, ScriptedLLM(classify=[classify("unrelated")]), categories=["credential_refusal"], resume=True)
    assert second["result"].stopped_reason == "completed" and second["result"].attempted == 1
    assert second["report"]["complete"] and second["report"]["meta"]["invocations"] == 2


def test_a_quota_stop_through_run_live_records_the_calls_it_made_before_failing(live_settings):
    llm = ScriptedLLM(classify=[classify("internal_it")], grade_private=[grade("insufficient")],
                      rewrite=[LLMQuotaError("429 exceeded your current quota")])
    out = _live(live_settings, llm, categories=["acl_restricted"], limit=3)
    first = out["result"].records["a007"]
    assert first["status"] == "quota"
    assert first["calls_before_error"] == 2                          # classify and the first grade were answered, the rewrite was refused
    assert out["report"]["summary"]["usage"]["calls_in_failed_questions"] == 2


def test_resume_refuses_a_different_model_a_changed_dataset_or_an_existing_run_id(live_settings, tmp_path):
    llm = ScriptedLLM(classify=[classify("unrelated")])
    _live(live_settings, llm, categories=["credential_refusal"], limit=1)
    with pytest.raises(FileExistsError):
        _live(live_settings, llm, categories=["credential_refusal"])                       # same id without --resume
    with pytest.raises(ValueError, match="model label"):
        _live(live_settings, llm, categories=["credential_refusal"], resume=True, model_label="another-model")
    changed = tmp_path / "changed.jsonl"
    changed.write_text(ANSWER_DATASET.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    changed.write_text(changed.read_text(encoding="utf-8").replace("file server", "file servers", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset changed"):
        _live(live_settings, llm, categories=["credential_refusal"], resume=True, dataset_path=changed)
    with pytest.raises(FileNotFoundError):
        _live(live_settings, llm, resume=True, run_id="never-started")


def test_an_inconsistent_dataset_is_refused_before_any_model_call(live_settings, tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "z1", "category": "answerable_core", "user": "employee", "question": "q?",
                               "expected_outcome": "answered", "expected_docs": ["missing.txt"]}) + "\n", encoding="utf-8")
    llm = ScriptedLLM()
    with pytest.raises(ValueError, match="inconsistent"):
        _live(live_settings, llm, dataset_path=bad)
    assert llm.calls == []


def test_run_isolation_never_touches_the_configured_data_folder(live_settings, tmp_path):
    _live(live_settings, ScriptedLLM(classify=[classify("unrelated")]), categories=["credential_refusal"], limit=1)
    assert not (tmp_path / "data" / "app.db").exists()                                      # make_settings' own data dir stays empty
    assert (tmp_path / "work" / "answer_it1" / "data" / "app.db").exists()


# ------------------------------------------------------------------------------------------------ not exposed over HTTP
def test_the_api_exposes_only_the_offline_retrieval_evaluation():
    from copilot.api.schemas import EvaluationRequest, EvaluationResponse
    assert set(EvaluationRequest.model_fields) == {"modes"}
    assert EvaluationResponse.model_fields["kind"].annotation.__args__ == ("retrieval",)
    source = (ROOT / "src" / "copilot" / "api" / "services.py").read_text(encoding="utf-8")
    assert "answer_runner" not in source and "answer_eval" not in source
    for path in (ROOT / "src" / "copilot" / "api").glob("*.py"):
        assert not re.search(r"answer_(runner|scoring|dataset|judge)", path.read_text(encoding="utf-8")), path.name
