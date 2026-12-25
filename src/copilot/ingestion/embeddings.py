"""Embedding model wrapper (HuggingFace all-MiniLM-L6-v2 via sentence-transformers).

Loaded lazily so importing the package (and running most tests) does not load torch.
The same object supplies the tokenizer used for chunk-size accounting, so chunk limits
match what the embedder actually reads.
"""
from __future__ import annotations

import logging
from typing import Protocol, Sequence

import numpy as np

log = logging.getLogger(__name__)


class EmbedderLike(Protocol):
    model_name: str
    dim: int

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...
    def count_tokens(self, text: str) -> int: ...


def normalize_rows(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (a / norms).astype(np.float32)


class Embedder:
    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            # NOTE: do not touch tokenizer.model_max_length; in sentence-transformers 6.x it
            # is the same value as model.max_seq_length and overriding it disables truncation.
            self._model = SentenceTransformer(self.model_name, device="cpu")
            log.info("loaded embedder %s", self.model_name)
        return self._model

    @property
    def dim(self) -> int:
        m = self._load()
        fn = getattr(m, "get_embedding_dimension", None) or m.get_sentence_embedding_dimension
        return int(fn())

    @property
    def max_seq_length(self) -> int:
        return int(self._load().max_seq_length)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not len(texts):
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self._load().encode(
            list(texts), batch_size=self.batch_size, convert_to_numpy=True,
            normalize_embeddings=False, show_progress_bar=False,
        )
        return normalize_rows(vecs)

    def count_tokens(self, text: str) -> int:
        """Word-piece tokens, excluding the two special tokens added by the model."""
        tokenizer = self._load().tokenizer
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None:
            # tokenizer.json ships fixed padding (128)/truncation until the first encode() resets them; clear both
            # so counts are the true word-piece count.
            backend.no_padding()
            backend.no_truncation()
            return len(backend.encode(text, add_special_tokens=False).ids)
        return len(tokenizer.encode(text, add_special_tokens=False, truncation=False, padding=False))
