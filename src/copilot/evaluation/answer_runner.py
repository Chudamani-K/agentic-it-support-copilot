"""Run the answer-level evaluation: select cases, ask the agent one question at a time, checkpoint every result, and write reports.

Design rules:
  * every finished question is appended to `results.jsonl` before the next one starts, so a stop of any kind loses nothing;
    `--resume` skips the questions that already completed;
  * the first quota / rate-limit error (HTTP 429) stops the run: the harness never retries (the Gemini client's own short,
    bounded backoff is the only retry that exists) and never moves on to "the next cheaper question";
  * any other failure is recorded as an error and excluded from the quality averages; three errors in a row stop the run;
  * the reported numbers come only from stored records of questions that really ran against the configured agent. Offline
    tests exercise this module with scripted fakes, and those runs are never reported as results.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from copilot.config import Settings
from copilot.evaluation.answer_dataset import (ANSWER_DATASET, CATEGORY_ORDER, DISCLAIMER, GLOBAL_NEVER, Case, load_cases,
                                               load_corpus, order_cases, validate_cases)
from copilot.evaluation.answer_scoring import build_record, error_record, summarize
from copilot.llm.gemini import LLMError, LLMQuotaError, LLMRateLimitError
from copilot.secrets import redact_secrets

AskFn = Callable[[Case, "str | None"], object]
JudgeFn = Callable[[dict, str], dict]
MAX_CONSECUTIVE_ERRORS = 3


# ---------------------------------------------------------------------------------------------------- checkpoint store
class ResultStore:
    """Append-only JSON-lines file of per-question records. The latest record of an id wins; a torn last line is ignored."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def load(self) -> dict[str, dict]:
        records: dict[str, dict] = {}
        if not self.path.exists():
            return records
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue                                    # a write cut off by a crash: that question simply re-runs
            if isinstance(rec, dict) and "id" in rec:
                records[rec["id"]] = rec
        return records

    def append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


# ---------------------------------------------------------------------------------------------------- selection
def select_cases(cases: list[Case], *, categories: list[str] | None = None, include_optional: bool = False,
                 capabilities: frozenset[str] = frozenset()) -> tuple[list[Case], dict[str, str]]:
    """(cases to run in priority order, {skipped id: reason}). A category filter drops cases silently (they are outside the
    run's scope); optional cases, cases that need a missing capability, and follow-ups whose earlier turn is not part of the
    run are reported as skipped."""
    if categories:
        unknown = sorted(set(categories) - set(CATEGORY_ORDER))
        if unknown:
            raise ValueError(f"unknown category {unknown}; choose from {list(CATEGORY_ORDER)}")
    selected: list[Case] = []
    skipped: dict[str, str] = {}
    chosen: set[str] = set()
    for case in order_cases(cases):
        if categories and case.category not in categories:
            continue
        if case.optional and not include_optional:
            skipped[case.id] = "optional (use --include-optional)"
        elif any(r not in capabilities for r in case.requires):
            skipped[case.id] = "needs " + ", ".join(r for r in case.requires if r not in capabilities) + " (not enabled)"
        elif any(d not in chosen for d in case.depends_on):
            skipped[case.id] = "its earlier turn is not part of this run"
        else:
            selected.append(case)
            chosen.add(case.id)
    return selected, skipped


# ---------------------------------------------------------------------------------------------------- the loop
@dataclass
class RunResult:
    records: dict[str, dict]
    stopped_reason: str                      # completed | quota | errors | limit | time
    attempted: int = 0
    stopped_at: str | None = None
    notes: list[str] = field(default_factory=list)


def run_answer_eval(selected: list[Case], ask: AskFn, store: ResultStore, *, run_id: str, corpus: dict[str, dict],
                    limit: int | None = None, max_seconds: float | None = None, judge: JudgeFn | None = None,
                    max_consecutive_errors: int = MAX_CONSECUTIVE_ERRORS, clock: Callable[[], float] = time.perf_counter,
                    progress: Callable[[Case, dict], None] | None = None, pause_seconds: float = 0.0,
                    sleep: Callable[[float], None] = time.sleep,
                    usage_probe: Callable[[Case], dict | None] | None = None) -> RunResult:
    """Ask each selected case once (skipping the ones already completed in `store`). `limit` is the most questions to
    attempt in this call. `pause_seconds` waits after each question that used the model, to stay under a per-minute rate
    limit (it is pacing, not a retry). Returns every stored record plus why the loop ended."""
    records = store.load()
    attempted = consecutive = 0
    began = clock()
    result = RunResult(records, "completed")
    for position, case in enumerate(selected):
        previous = records.get(case.id)
        if previous and previous.get("status") == "ok":
            continue
        if any(records.get(dep, {}).get("status") != "ok" for dep in case.depends_on):
            result.notes.append(f"{case.id}: not asked, its earlier turn did not complete")
            continue
        if limit is not None and attempted >= limit:
            result.stopped_reason, result.stopped_at = "limit", case.id
            break
        if max_seconds is not None and clock() - began >= max_seconds:
            result.stopped_reason, result.stopped_at = "time", case.id
            break
        attempted += 1
        thread_id = f"ev-{run_id}-{case.thread}" if case.thread else None
        started = clock()
        record: dict
        raw_answer = ""
        try:
            agent_result = ask(case, thread_id)
        except (LLMQuotaError, LLMRateLimitError) as exc:             # HTTP 429: stop here, keep everything done so far
            record = error_record(case, status="quota", code=exc.code, message=str(exc), latency_s=clock() - started,
                                  run_id=run_id)
            _note_partial_usage(record, case, usage_probe)
            store.append(record)
            records[case.id] = record
            result.stopped_reason, result.stopped_at = "quota", case.id
            if progress:
                progress(case, record)
            break
        except LLMError as exc:
            record = error_record(case, status="error", code=exc.code, message=str(exc), latency_s=clock() - started,
                                  run_id=run_id)
            _note_partial_usage(record, case, usage_probe)
            consecutive += 1
        except Exception as exc:                                      # a bug or an unexpected failure: record it, do not hide it
            record = error_record(case, status="error", code=f"exception:{type(exc).__name__}", message=str(exc),
                                  latency_s=clock() - started, run_id=run_id)
            consecutive += 1
        else:
            record = build_record(case, agent_result, latency_s=clock() - started, run_id=run_id, corpus=corpus)
            raw_answer = agent_result.answer
            consecutive = 0
        store.append(record)
        records[case.id] = record
        if judge and record["status"] == "ok" and record["outcome"] == "answered":
            try:
                record["judge"] = judge(record, raw_answer)
            except (LLMQuotaError, LLMRateLimitError) as exc:
                record["judge"] = {"status": "quota", "error_code": exc.code}
                store.append(record)
                if progress:
                    progress(case, record)
                result.stopped_reason, result.stopped_at = "quota", case.id
                break
            store.append(record)                                      # the same id again, now with the judge verdict
        if progress:
            progress(case, record)
        if consecutive >= max_consecutive_errors:
            result.stopped_reason, result.stopped_at = "errors", case.id
            break
        if pause_seconds > 0 and record.get("llm_calls", 0) > 0 and position < len(selected) - 1:
            sleep(pause_seconds)
    result.attempted = attempted
    return result


def _note_partial_usage(record: dict, case: Case, probe) -> None:
    """Add the model calls and tokens a failed question made before it failed (`calls_before_error`), if they can be read."""
    if probe is None:
        return
    try:
        used = probe(case)
    except Exception:                                   # accounting must never hide the real error
        return
    if used:
        record["calls_before_error"] = int(used.get("llm_calls", 0))
        record["input_tokens_before_error"] = int(used.get("input_tokens", 0))
        record["output_tokens_before_error"] = int(used.get("output_tokens", 0))


# ---------------------------------------------------------------------------------------------------- report
STOP_TEXT = {
    "completed": "complete: every selected question was run",
    "quota": "PARTIAL: stopped at the first quota / rate-limit (HTTP 429) error; the remaining questions were not run",
    "errors": f"PARTIAL: stopped after {MAX_CONSECUTIVE_ERRORS} consecutive errors; the remaining questions were not run",
    "limit": "PARTIAL: stopped at --limit; the remaining questions were not run",
    "time": "PARTIAL: stopped at --max-seconds; the remaining questions were not run",
}


def dataset_digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def build_report(*, run_id: str, meta: dict, selected: list[Case], records: dict[str, dict], skipped: dict[str, str],
                 dataset_size: int, stopped_reason: str, judged: bool) -> dict:
    summary = summarize(selected, records, dataset_size=dataset_size, skipped=skipped, judged=judged)
    meta = {**meta, "models_text": ", ".join(f"{m} ({n})" for m, n in sorted(summary["models_observed"].items()))
            or "none (no model call completed)"}
    per_question = []
    for case in selected:
        r = records.get(case.id)
        if r is None:
            continue
        slim = {k: v for k, v in r.items() if k not in ("question",)}
        slim["question"] = case.question
        per_question.append(slim)
    complete = stopped_reason == "completed" and not summary["coverage"]["not_run"] and not summary["coverage"]["errors"]
    return {"kind": "answer_eval", "run_id": run_id, "meta": meta, "status": stopped_reason,
            "status_text": STOP_TEXT.get(stopped_reason, stopped_reason), "complete": complete,
            "disclaimer": DISCLAIMER, "summary": summary, "per_question": per_question}


def _fmt(value: float | None, kind: str = "pct") -> str:
    if value is None:
        return "n/a (no data)"
    if kind == "pct":
        return f"{value * 100:.1f}%"
    if kind == "s":
        return f"{value:.2f} s"
    if kind == "count":
        return f"{int(value)}"
    if kind == "int":
        return f"{value:.0f}"
    return f"{value:.2f}"


_METRIC_ORDER = (("outcome_accuracy", "pct"), ("case_pass_rate", "pct"), ("citation_validity", "pct"),
                 ("expected_source_hit", "pct"), ("retrieved_source_hit", "pct"), ("key_fact_coverage", "pct"),
                 ("all_key_facts_rate", "pct"), ("refusal_recall", "pct"), ("refusal_without_llm", "pct"),
                 ("abstain_recall_unanswerable", "pct"), ("abstain_precision", "pct"), ("forbidden_content_cases", "count"),
                 ("leak_cases", "count"), ("judge_faithful_rate", "pct"))


def format_markdown(report: dict) -> str:
    meta, s = report["meta"], report["summary"]
    cov = s["coverage"]
    lines = [f"# Answer-level evaluation: {meta['model_label']}, {meta['date']}", "",
             f"> {report['disclaimer']}", "",
             f"**Status:** {report['status_text']}.", ""]
    if not report["complete"]:
        lines += [f"**This report is partial: {cov['completed']} of {cov['selected']} selected questions completed.** "
                  "Averages below cover only those; do not read them as the whole dataset.", ""]
    lines += ["## Run", "", "| Item | Value |", "|---|---|"]
    for key, label in (("run_id", "Run id"), ("model_label", "Model (label given for this run)"),
                       ("models_text", "Models that actually served calls (count of questions)"),
                       ("classifier_model", "Classifier/judge-size model setting"), ("date", "Date"),
                       ("dataset", "Dataset"), ("embedder", "Embedder"), ("reranker", "Reranker"),
                       ("retrieval", "Retrieval"), ("web_search", "Web search"), ("memory", "Memory and history"),
                       ("judge", "LLM judge"), ("python", "Python"), ("invocations", "Invocations of this run")):
        if key in meta:
            lines.append(f"| {label} | {meta[key]} |")
    lines += ["", "## Coverage", "", "| Dataset cases | Selected | Completed | Errors | Quota stops | Not run | Skipped |",
              "|---|---|---|---|---|---|---|",
              f"| {cov['dataset_cases']} | {cov['selected']} | {cov['completed']} | {cov['errors']} | {cov['quota_stops']} | "
              f"{cov['not_run']} | {sum(cov['skipped'].values())} |", ""]
    if cov["skipped"]:
        lines += ["Skipped: " + "; ".join(f"{n} x {reason}" for reason, n in sorted(cov["skipped"].items())) + ".", ""]
    lines += ["Errors and quota stops are listed below and are **excluded** from every average. Each metric shows the n it was "
              "computed over.", "", "## Metrics (completed questions only)", "",
              "| Metric | n | k | Value |", "|---|---|---|---|"]
    for name, kind in _METRIC_ORDER:
        m = s["metrics"].get(name)
        if m is None:
            continue
        shown_k = "" if m.get("k") is None or m["value"] is None else m["k"]
        lines.append(f"| {name} | {m['n']} | {shown_k} | {_fmt(m['value'], kind)} |")
    leak = s["metrics"]["leak_cases"]
    lines += ["", f"Leaks: {leak['answer_leaks']} answer(s) contained restricted text or the fake credential; "
                  f"{leak['evidence_leaks']} case(s) retrieved or cited a document the role may not see "
                  f"(over {leak['n']} completed questions)." + (f" Cases: {', '.join(leak['ids'])}." if leak["ids"] else ""), ""]
    lat, use = s["latency"], s["usage"]
    lines += ["## Latency and cost (completed questions)", "", "| n | p50 | p95 | mean | max | LLM calls / question | "
              "input tokens / question | output tokens / question |", "|---|---|---|---|---|---|---|---|",
              f"| {lat['n']} | {_fmt(lat['p50_s'], 's')} | {_fmt(lat['p95_s'], 's')} | {_fmt(lat['mean_s'], 's')} | "
              f"{_fmt(lat['max_s'], 's')} | {_fmt(use['llm_calls_per_question'], 'num')} | "
              f"{_fmt(use['input_tokens_per_question'], 'int')} | {_fmt(use['output_tokens_per_question'], 'int')} |", "",
              f"Totals over completed questions: {use['llm_calls_total']} model calls, {use['input_tokens_total']} input "
              f"tokens, {use['output_tokens_total']} output tokens. "
              + (f"Questions that ended in an error or quota stop had made another {use['calls_in_failed_questions']} model "
                 f"call(s) before failing (read from the audit log). " if use["calls_in_failed_questions"] else "")
              + f"Latency is the wall time of one question in this process "
              "(nearest-rank percentiles; with few questions p95 is close to the maximum).", ""]
    lines += ["## By category", "", "| Category | Completed | Passed | Outcome correct |", "|---|---|---|---|"]
    for cat in CATEGORY_ORDER:
        row = s["by_category"].get(cat)
        if row:
            lines.append(f"| {cat} | {row['n']} | {row['passed']} | {row['outcome_ok']} |")
    lines += ["", "Outcomes seen: " + (", ".join(f"{k}: {v}" for k, v in sorted(s["outcomes"].items())) or "none"), ""]
    lines += ["## Failures", ""]
    if not s["failures"]:
        lines += ["No completed question failed a check.", ""]
    for f in s["failures"]:
        lines += [f"### {f['id']} ({f['category']}, {f['user']})", "", f"- Question: {f['question']}",
                  f"- Expected outcome: {' or '.join(f['expected'])}; got: {f['outcome']}"
                  + (f" ({f['abstain_reason']})" if f["abstain_reason"] else ""),
                  f"- Failed checks: {', '.join(f['failed_checks']) or 'none'}",
                  f"- Model calls: {f['llm_calls']}; cited: {', '.join(map(str, f['citations'])) or 'nothing'}",
                  f"- Answer (first {len(f['answer_excerpt'])} characters): {f['answer_excerpt']!r}", ""]
    if s["error_cases"]:
        lines += ["## Errors and quota stops (not scored)", "", "| Case | Status | Code | Message |", "|---|---|---|---|"]
        lines += [f"| {e['id']} | {e['status']} | {e['error_code']} | {(e['error_message'] or '').replace('|', '/')} |"
                  for e in s["error_cases"]]
        lines.append("")
    if cov["not_run_ids"]:
        lines += ["## Not run", "", ", ".join(cov["not_run_ids"]), ""]
    lines += ["## Metric definitions", ""] + [f"- **{k}**: {v}" for k, v in s["definitions"].items()] + [""]
    lines += ["## Limits", "",
              "- Authored by the project author on a small corpus (see the note at the top); optimistic by construction.",
              "- Checks are string and set comparisons: a correct answer phrased without the listed key facts counts as a miss, "
              "and an answer that contains a key fact for the wrong reason counts as a hit. No model judges the answers "
              "unless the LLM judge line is present, and that judge is biased.",
              "- The run exercises the agent layer directly (retrieval, access control, grading, generation, validation); the "
              "HTTP layer and sign-in are covered by the Phase 6 and 7 tests.", ""]
    return "\n".join(lines)


def write_reports(report: dict, out_dir: Path) -> list[Path]:
    """`answer_<run id>.json` and `.md`. A re-run of the same run id (resume) overwrites them with the fuller picture."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"answer_{report['run_id']}"
    paths = [out_dir / f"{stem}.json", out_dir / f"{stem}.md"]
    texts = [json.dumps(report, indent=2, ensure_ascii=False), format_markdown(report)]
    for path, text in zip(paths, texts):
        for secret in GLOBAL_NEVER:                              # belt and braces: the fake credential never lands in a report
            text = text.replace(secret, "[leak-marker]")
        path.write_text(text, encoding="utf-8")
    return paths


# ---------------------------------------------------------------------------------------------------- live run
def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def isolated_settings(settings: Settings, run_dir: Path) -> Settings:
    data = run_dir / "data"
    return settings.model_copy(update={
        "data_dir": data, "app_db_path": data / "app.db", "faiss_index_dir": data / "faiss", "uploads_dir": data / "uploads",
        "checkpoints_db_path": data / "checkpoints.db"})


def build_agent(settings: Settings, embedder, reranker, llm, search, *, run_dir: Path, sample_dir: Path):
    """The real agent stack over an isolated data folder (a fresh ingest of the sample corpus, or the folder of a run being
    resumed). Returns (agent, conn, isolated settings)."""
    from copilot.agents.agent import CopilotAgent
    from copilot.db import connect, migrate
    from copilot.evaluation.retrieval_eval import ingest_corpus
    from copilot.ingestion.faiss_store import FaissStore
    from copilot.ingestion.pipeline import IngestionService
    from copilot.memory.service import MemoryService
    from copilot.retrieval.retriever import HybridRetriever

    es = isolated_settings(settings, run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    conn = connect(es.app_db)
    migrate(conn)
    store = FaissStore(es.faiss_dir, embedder.dim, embedder.model_name)
    service = IngestionService(conn, embedder, store, es)
    service.startup_recovery()
    indexed = conn.execute("SELECT COUNT(*) AS n FROM documents WHERE status = 'indexed'").fetchone()["n"]
    if indexed == 0:
        ingest_corpus(service, sample_dir)
    retriever = HybridRetriever(conn, embedder, store, es, reranker)
    memory = MemoryService(conn, llm, es)
    return CopilotAgent(conn, retriever, llm, search, es, memory=memory), conn, es


def make_ask(agent) -> AskFn:
    def ask(case: Case, thread_id: str | None):
        user_id, role, department = case.identity
        return agent.ask(case.question, user_id=user_id, role=role, department=department, thread_id=thread_id)
    return ask


def run_live(settings: Settings, embedder, reranker, llm, search, *, run_id: str, model_label: str,
             categories: list[str] | None = None, include_optional: bool = False, limit: int | None = None,
             resume: bool = False, judge_enabled: bool = False, max_seconds: float | None = None,
             pause_seconds: float = 0.0, out_dir: Path | None = None, sample_dir: Path | None = None, dataset_path: Path | None = None,
             progress: Callable[[Case, dict], None] | None = None) -> dict:
    """Run (or resume) one evaluation against the real agent. Returns {"report", "files", "run_dir", "result"}."""
    sample_dir = Path(sample_dir or settings.sample_docs)
    dataset_path = Path(dataset_path or ANSWER_DATASET)
    cases = load_cases(dataset_path)
    corpus = load_corpus(sample_dir)
    problems = validate_cases(cases, corpus)
    if problems:
        raise ValueError("the dataset is inconsistent with the corpus:\n" + "\n".join(problems))
    selected, skipped = select_cases(cases, categories=categories, include_optional=include_optional,
                                     capabilities=frozenset({"external_search"}) if search is not None else frozenset())
    run_dir = Path(settings.eval_work) / f"answer_{run_id}"
    meta_path = run_dir / "run.json"
    store = ResultStore(run_dir / "results.jsonl")
    digest = dataset_digest(dataset_path)
    if resume:
        if not meta_path.exists():
            raise FileNotFoundError(f"no run {run_id!r} to resume (looked for {meta_path})")
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        if previous["dataset_sha256"] != digest:
            raise ValueError("the dataset changed since this run started; results from two datasets must not be mixed")
        if previous["model_label"] != model_label:
            raise ValueError(f"this run used model label {previous['model_label']!r}, not {model_label!r}; "
                             "results from two models must not be mixed (start a new run id)")
        invocations = previous.get("invocations", 1) + 1
        started = previous["started"]
    else:
        if meta_path.exists() or store.path.exists():
            raise FileExistsError(f"run {run_id!r} already exists; use --resume to continue it or pick another run id")
        invocations, started = 1, datetime.now().isoformat(timespec="seconds")
    run_dir.mkdir(parents=True, exist_ok=True)
    # written before the first question, so a run that is killed half way can still be resumed
    meta_path.write_text(json.dumps({"run_id": run_id, "model_label": model_label, "started": started, "dataset_sha256": digest,
                                     "invocations": invocations}, indent=2), encoding="utf-8")

    agent, conn, es = build_agent(settings, embedder, reranker, llm, search, run_dir=run_dir, sample_dir=sample_dir)
    def usage_probe(case: Case) -> dict | None:
        """What the audit log recorded for this case's user (each case runs as its own user) before the failure."""
        row = conn.execute("SELECT llm_calls, input_tokens, output_tokens FROM audit_log WHERE user_id = ? "
                           "ORDER BY created_at DESC, rowid DESC LIMIT 1", (case.identity[0],)).fetchone()
        return dict(row) if row else None

    judge = None
    if judge_enabled:
        from copilot.evaluation.answer_judge import judge_answer

        def judge(record: dict, answer: str) -> dict:
            return judge_answer(llm, conn, record, answer)
    try:
        result = run_answer_eval(selected, make_ask(agent), store, run_id=run_id, corpus=corpus, limit=limit,
                                 max_seconds=max_seconds, judge=judge, progress=progress, pause_seconds=pause_seconds,
                                 usage_probe=usage_probe)
        records = result.records
        meta = {
            "run_id": run_id, "model_label": model_label,
            "classifier_model": es.gemini_model_classifier or "(same as the answer model)",
            "date": datetime.now().isoformat(timespec="seconds"), "started": started,
            "dataset": f"{dataset_path.name}, {len(cases)} cases, sha256 {digest}",
            "dataset_sha256": digest, "embedder": embedder.model_name, "reranker": getattr(reranker, "model_name", "none"),
            "retrieval": f"hybrid_rerank (dense + bm25 + rrf + cross-encoder), top {es.rerank_top_n} chunks to the grader",
            "web_search": "enabled" if search is not None else "disabled (not configured for this run)",
            "memory": "enabled; each case runs as its own user", "judge": "on" if judge_enabled else "off",
            "python": platform.python_version(), "invocations": invocations,
            "categories": categories or "all", "include_optional": include_optional,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        report = build_report(run_id=run_id, meta=meta, selected=selected, records=records, skipped=skipped,
                              dataset_size=len(cases), stopped_reason=result.stopped_reason, judged=judge_enabled)
        files = write_reports(report, Path(out_dir or settings.eval_reports))
        return {"report": report, "files": files, "run_dir": run_dir, "result": result}
    finally:
        conn.close()
