"""
Semantic embedding generation module using Sentence Transformers.

Uses `sentence-transformers/all-MiniLM-L6-v2` by default to map text chunks
and user queries into 384-dimensional L2-normalized dense vectors. Because all
vectors are unit-normalized (||v||_2 = 1), inner-product similarity equals
exact cosine similarity.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from contextlib import nullcontext
from functools import lru_cache
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIM = 384


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """
    L2-normalize a 1D or 2D NumPy array along the last axis.

    Zero-norm vectors are left as zeros without dividing by zero.
    Returns float32 vectors suitable for FAISS.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr

    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return (arr / norm).astype(np.float32) if norm > 1e-12 else arr.astype(np.float32)

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normalized = arr / safe_norms
    # Zero out rows that originally had zero norm
    normalized = np.where(norms > 1e-12, normalized, 0.0)
    return normalized.astype(np.float32)


@lru_cache(maxsize=4)
def load_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> Any:
    """
    Load and cache a SentenceTransformer model.

    Caching prevents expensive model reloading across Streamlit reruns,
    indexing calls, and repeated queries.
    """
    from sentence_transformers import SentenceTransformer

    logger.info("Loading embedding model: %s", model_name)
    try:
        # Prefer local cache first so offline runs avoid unnecessary network latency
        model = SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        model = SentenceTransformer(model_name)
    dim = (
        model.get_embedding_dimension()
        if hasattr(model, "get_embedding_dimension")
        else model.get_sentence_embedding_dimension()
    )
    logger.info(
        "Loaded embedding model '%s' (dimension=%d, max_seq_length=%s).",
        model_name,
        dim,
        getattr(model, "max_seq_length", "unknown"),
    )
    return model


class EmbeddingGenerator:
    """
    Generates normalized dense vector embeddings for document chunks and queries.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        model: Any | None = None,
        batch_size: int = 32,
        normalize: bool = True,
        query_cache_size: int = 256,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        self._model = model
        self.cache_hits = self.cache_misses = 0
        self._query_cache_size = max(0, int(query_cache_size))
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()

    @property
    def model(self) -> Any:
        if self._model is None:
            self._model = load_embedding_model(self.model_name)
        return self._model

    @property
    def dimension(self) -> int:
        if hasattr(self.model, "get_embedding_dimension"):
            dim = self.model.get_embedding_dimension()
        else:
            dim = self.model.get_sentence_embedding_dimension()
        return int(dim) if dim is not None else DEFAULT_EMBEDDING_DIM

    def embed_texts(
        self,
        texts: Sequence[str],
        batch_size: int | None = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """
        Convert a sequence of texts into a 2D float32 NumPy array of shape
        (len(texts), dimension).
        """
        if not texts:
            return np.empty((0, DEFAULT_EMBEDDING_DIM), dtype=np.float32)

        cleaned_inputs = [t if isinstance(t, str) and t.strip() else " " for t in texts]
        effective_batch = batch_size or self.batch_size

        try:
            import torch

            ctx = torch.inference_mode()
        except Exception:
            ctx = nullcontext()

        with ctx:
            embeddings = self.model.encode(
                cleaned_inputs,
                batch_size=effective_batch,
                show_progress_bar=show_progress_bar,
                convert_to_numpy=True,
                normalize_embeddings=self.normalize,
            )
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if self.normalize:
            norms = np.linalg.norm(arr, axis=1)
            if not np.allclose(norms, 1.0, atol=1e-5):
                arr = l2_normalize(arr)

        logger.info(
            "Generated embeddings with shape=%s, dtype=%s, normalized=%s.",
            arr.shape,
            arr.dtype,
            self.normalize,
        )
        return arr

    def embed_chunks(
        self,
        chunks: Sequence[dict[str, Any]],
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Embed the `text` field of a sequence of chunk dictionaries."""
        if not chunks:
            return np.empty((0, DEFAULT_EMBEDDING_DIM), dtype=np.float32)
        texts = [str(chunk.get("embedding_text", chunk["text"])) for chunk in chunks]
        tokenizer = getattr(self.model, "tokenizer", None)
        limit = getattr(self.model, "max_seq_length", None)
        if tokenizer and isinstance(limit, int):
            for text in texts:
                if len(tokenizer.encode(text, add_special_tokens=True, truncation=False)) > limit:
                    raise ValueError("Chunk exceeds embedding budget. Reduce chunk size or use token chunking.")
        return self.embed_texts(texts, batch_size=batch_size)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Convert a single natural-language query into a 2D float32 array of shape (1, dim)
        ready for FAISS index search. Uses an LRU cache for repeated queries.
        """
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        normalized_q = query.strip()
        if self._query_cache_size > 0 and normalized_q in self._query_cache:
            self.cache_hits += 1
            self._query_cache.move_to_end(normalized_q)
            return self._query_cache[normalized_q].copy()

        self.cache_misses += 1
        vec = self.embed_texts([normalized_q], batch_size=1)
        if self._query_cache_size > 0:
            self._query_cache[normalized_q] = vec.copy()
            while len(self._query_cache) > self._query_cache_size:
                self._query_cache.popitem(last=False)
        return vec
