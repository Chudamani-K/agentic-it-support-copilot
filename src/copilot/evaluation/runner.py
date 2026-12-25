"""Run the offline retrieval evaluation end to end: isolated ingest of the sample corpus, the four retrieval modes over the
labeled dataset, and JSON / CSV / Markdown reports. Shared by `scripts/run_retrieval_eval.py` and `POST /evaluation/run`.

No LLM is involved (no Gemini, no Tavily): only the local embedder, BM25 and the cross-encoder. The corpus goes into a
separate temporary data folder, never into the application's own database or index.
"""
import csv
import json
import platform
import shutil
import time
from datetime import datetime
from pathlib import Path

from copilot.config import Settings
from copilot.db import connect, migrate
from copilot.evaluation import DATASETS
from copilot.evaluation.retrieval_eval import format_markdown, ingest_corpus, load_dataset, run_retrieval_eval
from copilot.ingestion.faiss_store import FaissStore
from copilot.ingestion.pipeline import IngestionService
from copilot.retrieval.retriever import MODES, HybridRetriever


def new_stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]


def write_reports(report: dict, meta: dict, out_dir: Path, stamp: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path, csv_path = (out_dir / f"retrieval_{stamp}.{ext}" for ext in ("json", "md", "csv"))
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(format_markdown(report, meta), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mode", "id", "category", "role", "mrr", "recall@1", "recall@3", "recall@5", "ndcg@5",
                    "ranked_documents"])
        for mode, data in report["modes"].items():
            for q in data["per_question"]:
                m = q.get("metrics")
                w.writerow([mode, q["id"], q["category"], q["role"]] +
                           ([f"{m[k]:.4f}" for k in ("mrr", "recall@1", "recall@3", "recall@5", "ndcg@5")] if m else [""] * 5) +
                           [" | ".join(q["ranked_documents"])])
    return [json_path, md_path, csv_path]


def run_offline_retrieval_eval(settings: Settings, embedder, reranker, *, modes=MODES, sample_dir: Path | None = None,
                               dataset_path: Path | None = None, work_root: Path | None = None,
                               out_dir: Path | None = None, keep_work: bool = False) -> dict:
    """Returns {"stamp", "report", "meta", "counts", "files"}. `embedder` and `reranker` are the caller's (real models in
    production, fakes in tests). The isolated work folder is removed afterwards unless `keep_work`."""
    stamp = new_stamp()
    work_root = Path(work_root or settings.eval_work)
    work = work_root / stamp
    data = work / "data"
    eval_settings = settings.model_copy(update={
        "data_dir": data, "app_db_path": data / "app.db", "faiss_index_dir": data / "faiss", "uploads_dir": data / "uploads"})
    work.mkdir(parents=True, exist_ok=True)
    conn = connect(eval_settings.app_db)
    try:
        migrate(conn)
        store = FaissStore(eval_settings.faiss_dir, embedder.dim, embedder.model_name)
        service = IngestionService(conn, embedder, store, eval_settings)
        counts = ingest_corpus(service, Path(sample_dir or settings.sample_docs))
        retriever = HybridRetriever(conn, embedder, store, eval_settings, reranker)
        dataset = load_dataset(Path(dataset_path or DATASETS / "retrieval_dataset.jsonl"))
        started = time.time()
        report = run_retrieval_eval(retriever, dataset, modes=tuple(modes))
        meta = {
            "date": datetime.now().isoformat(timespec="seconds"), "embedder": embedder.model_name,
            "reranker": getattr(reranker, "model_name", "none"), "chunks": sum(counts.values()),
            "python": platform.python_version(),
            "settings": f"dense_top_k={settings.dense_top_k}, bm25_top_k={settings.bm25_top_k}, rrf_k={settings.rrf_k}, "
                        f"rerank_max_candidates={settings.rerank_max_candidates}, chunk_size={settings.chunk_size_tokens}",
            "modes": ", ".join(modes), "runtime_s": round(time.time() - started, 1),
        }
        report["meta"] = meta
        files = write_reports(report, meta, Path(out_dir or settings.eval_reports), stamp)
        return {"stamp": stamp, "report": report, "meta": meta, "counts": counts, "files": files}
    finally:
        conn.close()
        if not keep_work and work.parent == work_root and work.name == stamp:   # only the folder created above
            shutil.rmtree(work, ignore_errors=True)
