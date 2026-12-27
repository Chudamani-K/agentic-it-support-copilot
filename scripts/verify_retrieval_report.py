r"""Re-check a saved retrieval evaluation report without trusting its summary.

    python scripts\verify_retrieval_report.py [path-to-report.json]      (default: newest in data\eval_reports\)

Recomputes every mode's overall and per-category averages from the per-question records, confirms that each
question's recorded ranking is consistent with its recorded metrics, and that no access-control leak was recorded.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from copilot.evaluation.retrieval_metrics import mean_metrics  # noqa: E402


def main() -> int:
    reports = ROOT / "data" / "eval_reports"
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else max(reports.glob("retrieval_*.json"), key=lambda p: p.stat().st_mtime)
    report = json.loads(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    print(f"report: {path}")
    for mode, data in report["modes"].items():
        ranked = [q for q in data["per_question"] if "metrics" in q]
        recomputed = mean_metrics([q["metrics"] for q in ranked])
        for key, value in data["overall"].items():
            if abs(recomputed[key] - value) > 1e-9:
                problems.append(f"{mode}: overall {key} reported {value} but recomputed {recomputed[key]}")
        cats: dict[str, list] = {}
        for q in ranked:
            cats.setdefault(q["category"], []).append(q["metrics"])
        for cat, vals in cats.items():
            re_c = mean_metrics(vals)
            for key, value in data["by_category"][cat].items():
                if key != "n" and abs(re_c[key] - value) > 1e-9:
                    problems.append(f"{mode}/{cat}: {key} reported {value} but recomputed {re_c[key]}")
        for q in ranked:                                  # a question with MRR 1.0 must have recall@5 > 0, etc.
            m = q["metrics"]
            if (m["mrr"] > 0) != (m["recall@5"] > 0):      # reports keep the top 5, so both are true or both false
                problems.append(f"{mode}/{q['id']}: inconsistent mrr/recall ({m['mrr']}, {m['recall@5']})")
            if m["mrr"] == 1.0 and m["hit@1"] != 1.0:
                problems.append(f"{mode}/{q['id']}: mrr 1.0 without hit@1")
        print(f"  {mode:<14} questions={len(ranked)}  mrr={data['overall']['mrr']:.4f}  recall@3={data['overall']['recall@3']:.4f}  "
              f"ndcg@5={data['overall']['ndcg@5']:.4f}")
    if report.get("acl_leaks"):
        problems.append(f"{report['acl_leaks']} access-control leaks recorded")
    print("RESULT:", "OK, report is internally consistent" if not problems else "PROBLEMS")
    for p in problems:
        print("  -", p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
