"""Retrieval evaluation: compares dense, bm25, hybrid and hybrid+rerank on a labeled question set.

Relevance is defined on chunks: a chunk is relevant to a question if it belongs to the labeled document and its
text contains the labeled answer phrase (whitespace- and case-insensitive). The corpus is ingested into an
isolated temporary data directory, so the evaluation never touches the application's own data.

Caveat that every report states: the corpus and the questions were authored by the same party (the project
author), so absolute numbers are optimistic; the value is the *relative* comparison between modes.
"""
from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path

from copilot.auth import scope_for
from copilot.config import Settings
from copilot.evaluation.retrieval_metrics import evaluate_query, mean_metrics
from copilot.retrieval.retriever import MODES, HybridRetriever

KS = (1, 3, 5)
RANKED_CATEGORIES_EXCLUDED = ("unanswerable", "restricted_employee")   # no relevant chunk is expected


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def load_dataset(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids")
    return rows


def relevant_chunk_ids(conn, relevant: list[dict]) -> set[str]:
    """Chunk ids (of currently indexed documents) matching any labeled (document, phrase) pair."""
    rows = conn.execute(
        "SELECT c.chunk_id, d.document_name, c.text FROM chunks c "
        "JOIN documents d ON d.document_id = c.document_id AND d.version = c.version WHERE d.status = 'indexed'"
    ).fetchall()
    out: set[str] = set()
    for item in relevant:
        phrase = norm(item["phrase"])
        for r in rows:
            if r["document_name"] == item["document"] and phrase in norm(r["text"]):
                out.add(r["chunk_id"])
    return out


def ingest_corpus(service, sample_dir: Path) -> dict:
    manifest = json.loads((sample_dir / "manifest.json").read_text(encoding="utf-8"))
    results = {}
    for entry in manifest:
        path = sample_dir / entry["file"]
        r = service.ingest(path.read_bytes(), path.name, category=entry["category"],
                           department=entry["department"], access_level=entry["access_level"])
        if r.status != "indexed":
            raise RuntimeError(f"{entry['file']}: {r.status} {r.message}")
        results[entry["file"]] = r.chunk_count
    return results


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def run_retrieval_eval(retriever: HybridRetriever, dataset: list[dict], modes=MODES, top_k: int = 5) -> dict:
    conn = retriever.conn
    labeled: list[dict] = []
    problems = []
    for row in dataset:
        rel = relevant_chunk_ids(conn, row["relevant"])
        if row["category"] not in RANKED_CATEGORIES_EXCLUDED and not rel:
            problems.append(f"{row['id']}: labeled phrase matched no chunk ({row['question']!r})")
        labeled.append({**row, "relevant_chunks": rel})
    if problems:
        raise RuntimeError("dataset labels do not match the indexed corpus:\n" + "\n".join(problems))

    # warm-up so model load time is not counted in per-query latency
    retriever.retrieve("warm up", scope_for("admin", "it"), "hybrid_rerank" if retriever.reranker else "hybrid")

    report: dict = {"modes": {}, "n_questions": len(dataset), "ks": list(KS), "leaks": []}
    for mode in modes:
        per_query, per_cat, latencies, stage_ms = [], {}, [], {}
        top1 = {"answerable": [], "unanswerable": []}
        rows_out = []
        for row in labeled:
            scope = scope_for(row["role"], row["department"])
            res = retriever.retrieve(row["question"], scope, mode)
            final = res.final[:top_k]
            for c in final:                                   # independent ACL oracle over every returned chunk
                if not scope.allows(c.chunk.access_level, c.chunk.department):
                    report["leaks"].append({"id": row["id"], "mode": mode, "chunk": c.chunk_id,
                                            "document": c.chunk.document_name})
            latencies.append(res.total_ms)
            for st in res.stages:
                stage_ms.setdefault(st.name, []).append(st.duration_ms)
            ranked = [c.chunk_id for c in final]
            entry = {"id": row["id"], "category": row["category"], "role": row["role"],
                     "ranked_documents": [c.chunk.document_name for c in final]}
            if row["category"] in RANKED_CATEGORIES_EXCLUDED:
                best = final[0] if final else None
                score = None if best is None else (best.rerank_score if best.rerank_score is not None else best.dense_score)
                top1["unanswerable"].append(score)
                entry["top1_score"] = score
                entry["returned"] = len(final)
            else:
                m = evaluate_query(ranked, row["relevant_chunks"], KS)
                per_query.append(m)
                per_cat.setdefault(row["category"], []).append(m)
                best = final[0] if final else None
                top1["answerable"].append(None if best is None else (
                    best.rerank_score if best.rerank_score is not None else best.dense_score))
                entry["metrics"] = m
                entry["n_relevant_chunks"] = len(row["relevant_chunks"])
            rows_out.append(entry)
        report["modes"][mode] = {
            "overall": mean_metrics(per_query),
            "n_ranked_questions": len(per_query),
            "by_category": {c: {"n": len(v), **mean_metrics(v)} for c, v in sorted(per_cat.items())},
            "latency_ms": {"mean": statistics.fmean(latencies), "p50": _pct(latencies, 0.5), "p95": _pct(latencies, 0.95)},
            "stage_ms_mean": {k: statistics.fmean(v) for k, v in stage_ms.items()},
            "top1_score": {
                "answerable": _summ(top1["answerable"]), "unanswerable_or_restricted": _summ(top1["unanswerable"]),
                "note": ("rerank logit for hybrid_rerank, cosine for dense/hybrid, None for bm25-only; "
                         "this is the signal Phase 4 evidence grading can use to refuse"),
            },
            "per_question": rows_out,
        }
    report["acl_leaks"] = len(report["leaks"])
    return report


def _summ(values: list) -> dict:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "min": min(vals), "mean": statistics.fmean(vals), "max": max(vals)}


def format_markdown(report: dict, meta: dict) -> str:
    lines = ["# Retrieval evaluation", ""]
    for k, v in meta.items():
        lines.append(f"- **{k}**: {v}")
    lines += ["", f"Questions: {report['n_questions']} "
              f"(ranking metrics over {next(iter(report['modes'].values()))['n_ranked_questions']} answerable ones). "
              f"ACL leaks across all modes: **{report['acl_leaks']}**.", "",
              "> Corpus and questions were written by the project author, so absolute numbers are optimistic; "
              "compare the modes with each other.", ""]
    cols = [f"recall@{k}" for k in KS] + [f"precision@{k}" for k in KS] + ["mrr"] + [f"ndcg@{k}" for k in KS]
    lines.append("| mode | " + " | ".join(cols) + " | p50 ms | p95 ms |")
    lines.append("|---|" + "---|" * (len(cols) + 2))
    for mode, data in report["modes"].items():
        o = data["overall"]
        lines.append(f"| {mode} | " + " | ".join(f"{o[c]:.3f}" for c in cols) +
                     f" | {data['latency_ms']['p50']:.0f} | {data['latency_ms']['p95']:.0f} |")
    for mode, data in report["modes"].items():
        lines += ["", f"## {mode} by category", "", "| category | n | recall@3 | mrr | ndcg@5 |", "|---|---|---|---|---|"]
        for cat, v in data["by_category"].items():
            lines.append(f"| {cat} | {v['n']} | {v['recall@3']:.3f} | {v['mrr']:.3f} | {v['ndcg@5']:.3f} |")
    return "\n".join(lines) + "\n"
