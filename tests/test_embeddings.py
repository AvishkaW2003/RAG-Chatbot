"""Unit tests for embedding generation and vector normalization."""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np
import pytest

from src.embeddings import DEFAULT_EMBEDDING_DIM, EmbeddingGenerator, l2_normalize


class FakeSentenceTransformer:
    """Deterministic lightweight stand-in producing 384-d vectors for fast tests."""

    def __init__(self, dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        self._dim = dim
        self.max_seq_length = 256
        self.calls: list[int] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(
        self,
        sentences: Sequence[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        self.calls.append(batch_size)
        rows = []
        for s in sentences:
            seed = int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            vec = rng.normal(size=self._dim).astype(np.float32)
            rows.append(vec)
        arr = np.vstack(rows)
        if normalize_embeddings:
            arr = l2_normalize(arr)
        return arr


class TestNormalization:
    def test_l2_normalize_unit_norms(self) -> None:
        mat = np.array([[3.0, 4.0], [1.0, 2.0, ]], dtype=np.float32)
        normed = l2_normalize(mat)
        norms = np.linalg.norm(normed, axis=1)
        np.testing.assert_allclose(norms, np.ones(2), atol=1e-6)
        np.testing.assert_allclose(normed[0], np.array([0.6, 0.8], dtype=np.float32), atol=1e-6)

    def test_l2_normalize_handles_zero_vector(self) -> None:
        mat = np.array([[0.0, 0.0, 0.0], [0.0, 3.0, 4.0]], dtype=np.float32)
        normed = l2_normalize(mat)
        assert np.allclose(normed[0], np.zeros(3))
        assert np.isclose(np.linalg.norm(normed[1]), 1.0, atol=1e-6)


class TestEmbeddingGenerator:
    def test_embed_texts_shape_dtype_and_normalization(self) -> None:
        fake_model = FakeSentenceTransformer()
        gen = EmbeddingGenerator(model=fake_model, batch_size=2)
        assert gen.dimension == 384

        vectors = gen.embed_texts(["Chunk one text.", "Chunk two text.", "Chunk three text."])
        assert vectors.shape == (3, 384)
        assert vectors.dtype == np.float32
        norms = np.linalg.norm(vectors, axis=1)
        np.testing.assert_allclose(norms, np.ones(3), atol=1e-5)

    def test_embed_chunks_and_empty_inputs(self) -> None:
        fake_model = FakeSentenceTransformer()
        gen = EmbeddingGenerator(model=fake_model)

        empty_vecs = gen.embed_texts([])
        assert empty_vecs.shape == (0, 384)

        chunk_vecs = gen.embed_chunks([{"text": "Alpha"}, {"text": "Beta"}], batch_size=1)
        assert chunk_vecs.shape == (2, 384)
        assert fake_model.calls[-1] == 1

    def test_embed_query_shape_and_validation(self) -> None:
        fake_model = FakeSentenceTransformer()
        gen = EmbeddingGenerator(model=fake_model)

        q_vec = gen.embed_query("What is FAISS?")
        assert q_vec.shape == (1, 384)
        assert np.isclose(np.linalg.norm(q_vec[0]), 1.0, atol=1e-5)

        calls_before = len(fake_model.calls)
        q_vec_cached = gen.embed_query("What is FAISS?")
        assert len(fake_model.calls) == calls_before
        np.testing.assert_allclose(q_vec, q_vec_cached)

        with pytest.raises(ValueError):
            gen.embed_query("   ")
