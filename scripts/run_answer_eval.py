r"""Answer-level evaluation with the REAL models (Gemini). Phase 8.

    .\.venv\Scripts\python.exe scripts\run_answer_eval.py --validate-only            # dataset checks only: no models, no network
    .\.venv\Scripts\python.exe scripts\run_answer_eval.py --plan                     # print the run order, run nothing
    .\.venv\Scripts\python.exe scripts\run_answer_eval.py --limit 10                 # at most 10 questions, in priority order
    .\.venv\Scripts\python.exe scripts\run_answer_eval.py --categories credential_refusal,acl_restricted
    .\.venv\Scripts\python.exe scripts\run_answer_eval.py --run-id mine1 --resume    # continue after a quota stop

Every question runs against the real agent over an isolated copy of the sample corpus (data\eval_work\answer_<run id>\; the
application's own data\ is never touched). Each finished question is written to results.jsonl in that folder before the
next one starts. The FIRST quota / rate-limit (429) error stops the run; nothing is retried; nothing is fabricated. Reports go to
data\eval_reports\answer_<run id>.md and .json (a partial run says so at the top).

Model: --model sets the Gemini answer model for this run and is recorded in the report; without it the configured default is
used (GEMINI_MODEL in the process environment overrides the default for one shell). The report also lists the models that
really served the calls. The key is read from your local .env and is never printed.
Optional: --include-optional (web-search and memory cases), --web-search (needs TAVILY_API_KEY), --judge (a biased LLM check,
reported separately), --max-seconds N (stop gracefully after N seconds), --pause-seconds N (pacing between questions that used
the model, to stay under a per-minute limit; it is not a retry).
Exit status: 0 complete, 2 stopped early (quota, errors, limit, time), 1 a leak was found, 3 could not start.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from copilot.config import get_settings  # noqa: E402
from copilot.evaluation.answer_dataset import (ANSWER_DATASET, CATEGORY_ORDER, load_cases, load_corpus,  # noqa: E402
                                               validate_cases)
from copilot.evaluation.answer_runner import new_run_id, run_live, select_cases  # noqa: E402

_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,19}$")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", help="Gemini answer model for this run (also recorded in the report)")
    ap.add_argument("--limit", type=int, help="most questions to ask in this invocation")
    ap.add_argument("--categories", help="comma-separated: " + ", ".join(CATEGORY_ORDER))
    ap.add_argument("--include-optional", action="store_true", help="also run the optional (web-search, memory) cases")
    ap.add_argument("--web-search", action="store_true", help="enable Tavily web search (needs TAVILY_API_KEY)")
    ap.add_argument("--judge", action="store_true", help="add the optional LLM faithfulness judge (biased; reported separately)")
    ap.add_argument("--run-id", help="name of this run (default: a timestamp)")
    ap.add_argument("--resume", action="store_true", help="continue the run named by --run-id, skipping completed questions")
    ap.add_argument("--max-seconds", type=float, help="stop gracefully after this many seconds")
    ap.add_argument("--pause-seconds", type=float, default=0.0,
                    help="wait this long after each question that used the model (pacing under a per-minute limit; not a retry)")
    ap.add_argument("--validate-only", action="store_true", help="check the dataset against the corpus and exit (no models)")
    ap.add_argument("--plan", action="store_true", help="print the run order and exit")
    ap.add_argument("--dataset", type=Path, default=ANSWER_DATASET)
    args = ap.parse_args()
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be at least 1")
    if args.resume and not args.run_id:
        ap.error("--resume needs --run-id")
    run_id = args.run_id or new_run_id()
    if not _RUN_ID.match(run_id):
        ap.error("--run-id must be 1-20 characters: letters, digits, '.', '_' or '-'")
    categories = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None

    settings = get_settings()
    if args.model:
        settings = settings.model_copy(update={"gemini_model": args.model})
    model_label = settings.gemini_model

    try:
        cases = load_cases(args.dataset)
        corpus = load_corpus(settings.sample_docs)
    except (OSError, ValueError) as exc:
        print(f"ERROR: cannot load the dataset: {exc}")
        return 3
    problems = validate_cases(cases, corpus)
    if problems:
        print("ERROR: the dataset is inconsistent with the corpus:")
        for p in problems:
            print("  -", p)
        return 3
    try:
        selected, skipped = select_cases(cases, categories=categories, include_optional=args.include_optional,
                                         capabilities=frozenset({"external_search"}) if args.web_search else frozenset())
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 3
    print(f"dataset: {args.dataset.name}, {len(cases)} cases, valid against the sample corpus; "
          f"{len(selected)} selected, {len(skipped)} skipped")
    if args.validate_only:
        return 0
    if args.plan:
        for i, c in enumerate(selected, start=1):
            print(f"  {i:>2}. {c.id}  {c.category:<19} {c.user:<9} {c.question[:70]}")
        for cid, why in skipped.items():
            print(f"  skipped {cid}: {why}")
        return 0
    if settings.gemini_api_key is None or not settings.gemini_api_key.get_secret_value().strip():
        print("ERROR: GEMINI_API_KEY is not set in your local .env; nothing was run.")
        return 3
    if args.web_search and not settings.tavily_api_key:
        print("ERROR: --web-search needs TAVILY_API_KEY in your local .env; nothing was run.")
        return 3

    from copilot.ingestion.embeddings import Embedder
    from copilot.llm.gemini import GeminiClient
    from copilot.retrieval.rerank import CrossEncoderReranker
    from copilot.tools.tavily import TavilySearch

    embedder = Embedder(settings.embedding_model, settings.embedding_batch_size)
    reranker = CrossEncoderReranker(settings.reranker_model, settings.reranker_batch_size, settings.reranker_max_length)
    reranker.score("warm up", ["warm up"])
    llm = GeminiClient(settings)
    search = TavilySearch(settings) if args.web_search else None

    total = len(selected)
    position = {c.id: i for i, c in enumerate(selected, start=1)}

    def progress(case, record) -> None:
        if record["status"] == "ok":
            verdict = "PASS" if record["checks"]["passed"] else "FAIL " + ",".join(record["checks"]["failed"])
            print(f"[{position[case.id]:>2}/{total}] {case.id} {case.category:<19} {record['outcome']:<10} {verdict}  "
                  f"{record['latency_s']:.1f}s  {record['llm_calls']} calls", flush=True)
        else:
            print(f"[{position[case.id]:>2}/{total}] {case.id} {case.category:<19} {record['status'].upper()} "
                  f"{record['error_code']}  {record['latency_s']:.1f}s", flush=True)

    print(f"run {run_id}: model {model_label}, web search {'on' if search else 'off'}, judge {'on' if args.judge else 'off'}"
          f"{', resuming' if args.resume else ''}", flush=True)
    try:
        out = run_live(settings, embedder, reranker, llm, search, run_id=run_id, model_label=model_label,
                       categories=categories, include_optional=args.include_optional, limit=args.limit,
                       resume=args.resume, judge_enabled=args.judge, max_seconds=args.max_seconds,
                       pause_seconds=max(0.0, args.pause_seconds), dataset_path=args.dataset, progress=progress)
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 3
    report, result = out["report"], out["result"]
    s = report["summary"]
    cov = s["coverage"]
    print()
    print(report["status_text"])
    print(f"model label: {model_label}; models that served calls: {report['meta']['models_text']}")
    print(f"selected {cov['selected']}, completed {cov['completed']}, errors {cov['errors']}, quota stops {cov['quota_stops']}, "
          f"not run {cov['not_run']}, skipped {sum(cov['skipped'].values())}")
    for name in ("outcome_accuracy", "case_pass_rate", "citation_validity", "expected_source_hit", "key_fact_coverage",
                 "refusal_without_llm", "abstain_recall_unanswerable", "abstain_precision", "leak_cases"):
        m = s["metrics"][name]
        shown = "n/a" if m["value"] is None else (f"{m['value']:.0f}" if name == "leak_cases" else f"{m['value'] * 100:.1f}%")
        print(f"  {name:<28} {shown:>8}   (n={m['n']})")
    print(f"latency p50 {s['latency']['p50_s']}, p95 {s['latency']['p95_s']} s; "
          f"{s['usage']['llm_calls_total']} model calls in total")
    for f in out["files"]:
        print("report:", f)
    print("checkpoint folder:", out["run_dir"])
    if result.stopped_reason != "completed":
        print(f"stopped: {result.stopped_reason} at {result.stopped_at}; continue with --run-id {run_id} --resume")
    if s["metrics"]["leak_cases"]["k"]:
        return 1
    return 0 if result.stopped_reason == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
