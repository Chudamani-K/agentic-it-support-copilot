import dataclasses
import logging

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool

from copilot.api.deps import AdminUser, ServicesDep
from copilot.api.errors import ApiError
from copilot.api.schemas import ErrorResponse, EvaluationRequest, EvaluationResponse, ReconcileResponse
from copilot.config import PROJECT_ROOT
from copilot.retrieval.retriever import MODES

router = APIRouter(tags=["admin"])
log = logging.getLogger("copilot.api.admin")


@router.post("/admin/reconcile", response_model=ReconcileResponse, summary="Repair FAISS against SQLite (administrators only)")
def reconcile(request: Request, user: AdminUser, services: ServicesDep) -> ReconcileResponse:
    """Runs the same reconcile the start-up recovery uses: vectors missing from the index are re-added from SQLite,
    extra ones removed, the file rebuilt if it was corrupt. (docs/PHASE1_ARCHITECTURE.md §17.6; the design names this
    `/admin/index/reconcile`, the Phase 6 brief `/admin/reconcile`.)"""
    with services.guard():
        report = services.ingestion.reconcile()
    log.info("reconcile", extra={"event": "reconcile", "request_id": request.state.request_id, "user": user.user_id,
                                 "count": report.added + report.removed})
    return ReconcileResponse(**dataclasses.asdict(report))


@router.post("/evaluation/run", response_model=EvaluationResponse,
             responses={409: {"model": ErrorResponse}, 501: {"model": ErrorResponse}},
             summary="Run the offline retrieval evaluation (administrators only; no LLM is called)")
async def run_evaluation(request: Request, user: AdminUser, services: ServicesDep,
                         body: EvaluationRequest | None = None) -> EvaluationResponse:
    """Ingests the sample corpus into an isolated temporary folder (never the live index), compares dense / BM25 / hybrid /
    hybrid+rerank on the labeled questions with the server's own embedder and reranker, and writes JSON/CSV/Markdown
    reports under `data/eval_reports/`. Takes tens of seconds with the real models. Answer-level evaluation (which
    would call Gemini) is Phase 8 and is deliberately not available here."""
    if services.eval_runner is None:
        raise ApiError(501, "not_available", "Evaluation is not available on this server.")
    modes = list(body.modes) if body and body.modes else list(MODES)
    if not services.eval_lock.acquire(blocking=False):
        raise ApiError(409, "already_running", "An evaluation is already running.")
    try:
        run = await run_in_threadpool(services.eval_runner, modes)
    finally:
        services.eval_lock.release()
    report, meta = run["report"], run["meta"]
    summary = {mode: {"overall": data["overall"], "n_ranked_questions": data["n_ranked_questions"],
                      "latency_ms": data["latency_ms"]} for mode, data in report["modes"].items()}
    files = []
    for f in run["files"]:                                           # project-relative when possible, never an absolute path
        try:
            files.append(f.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix())
        except ValueError:
            files.append(f.name)
    log.info("evaluation", extra={"event": "evaluation", "request_id": request.state.request_id, "user": user.user_id,
                                  "count": report["n_questions"]})
    return EvaluationResponse(
        run_id=run["stamp"], n_questions=report["n_questions"], acl_leaks=report["acl_leaks"], modes=summary,
        runtime_s=meta["runtime_s"], report_files=files,
        note="Corpus and questions were written by the project author, so absolute numbers are optimistic; compare the modes.")
