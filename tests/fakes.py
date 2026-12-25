"""Test doubles. FakeEmbedder is a deterministic hashing bag-of-words embedder used ONLY to test
ingestion and index mechanics without downloading a model; it is never used for evaluation."""
from __future__ import annotations

import hashlib
import re

import numpy as np

from copilot.ingestion.embeddings import normalize_rows


class FakeEmbedder:
    model_name = "fake-hash-384"
    dim = 384

    def __init__(self) -> None:
        self.encode_calls = 0

    def encode(self, texts) -> np.ndarray:
        self.encode_calls += 1
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                h = int(hashlib.md5(word.encode()).hexdigest(), 16)
                out[row, h % self.dim] += 1.0
            if not out[row].any():
                out[row, 0] = 1.0
        return normalize_rows(out)

    def count_tokens(self, text: str) -> int:
        return len(text.split())
