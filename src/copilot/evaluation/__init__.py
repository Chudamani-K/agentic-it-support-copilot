"""Evaluation: labeled datasets, ranking metrics and the retrieval evaluation harness.

datasets/            labeled question sets (JSONL) shipped with the code
retrieval_metrics.py Recall@K, Precision@K, MRR, nDCG@K
retrieval_eval.py    runs dense / bm25 / hybrid / hybrid_rerank over a dataset
Run with `python scripts\\run_retrieval_eval.py`; reports go to data\\eval_reports\\.
"""
from pathlib import Path

DATASETS = Path(__file__).resolve().parent / "datasets"
