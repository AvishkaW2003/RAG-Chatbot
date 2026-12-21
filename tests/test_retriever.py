"""Unit tests for FAISS vector store and semantic retriever."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.embeddings import EmbeddingGenerator, l2_normalize
from src.retriever import SemanticRetriever
from src.vector_store import FaissVectorStore, VectorStoreError
from tests.test_embeddings import FakeSentenceTransformer


def _make_normalized_vectors(rows: list[list[float]]) -> np.ndarray:
    return l2_normalize(np.array(rows, dtype=np.float32))


class TestFaissVectorStore:
    def test_add_search_save_and_reload(self, tmp_path: Path) -> None:
        idx_path = tmp_path / "vector_index.faiss"
        meta_path = tmp_path / "chunks.json"

        store = FaissVectorStore(dimension=4, index_path=idx_path, metadata_path=meta_path)
        chunks = [
            {"chunk_id": "d1_p1_c0", "document_id": "d1", "source": "doc1.pdf", "page": 1, "text": "Vectors"},
            {"chunk_id": "d1_p2_c1", "document_id": "d1", "source": "doc1.pdf", "page": 2, "text": "Ollama"},
        ]
        vecs = _make_normalized_vectors([[1, 0, 0, 0], [0, 1, 0, 0]])
        summary = store.add_chunks(chunks, vecs)
        assert summary == {"added": 2, "skipped_duplicates": 0, "total": 2}

        store.save()
        reloaded = FaissVectorStore.load(idx_path, meta_path, expected_dimension=4)
        assert reloaded.size == 2
        assert reloaded.has_document("d1")

        query = _make_normalized_vectors([[0.9, 0.1, 0, 0]])
        hits = reloaded.search(query, top_k=2)
        assert len(hits) == 2
        assert hits[0]["chunk_id"] == "d1_p1_c0"
        assert hits[0]["score"] > hits[1]["score"]

    def test_duplicate_document_prevention(self) -> None:
        store = FaissVectorStore(dimension=3)
        c1 = [{"chunk_id": "d1_c0", "document_id": "doc_1", "source": "a.pdf", "page": 1, "text": "Hello"}]
        v1 = _make_normalized_vectors([[1, 0, 0]])

        first = store.add_chunks(c1, v1, skip_duplicates=True)
        second = store.add_chunks(c1, v1, skip_duplicates=True)
        assert first["added"] == 1
        assert second["added"] == 0
        assert second["skipped_duplicates"] == 1
        assert store.size == 1

    def test_dimension_mismatch_raises(self) -> None:
        store = FaissVectorStore(dimension=4)
        c1 = [{"chunk_id": "c0", "document_id": "d1", "source": "a.pdf", "page": 1, "text": "Hello"}]
        bad_vecs = _make_normalized_vectors([[1, 0, 0]])  # dim 3 instead of 4
        with pytest.raises(VectorStoreError):
            store.add_chunks(c1, bad_vecs)

    def test_clear_and_rebuild(self, tmp_path: Path) -> None:
        idx_path = tmp_path / "idx.faiss"
        meta_path = tmp_path / "chunks.json"
        store = FaissVectorStore(dimension=3, index_path=idx_path, metadata_path=meta_path)
        chunks = [{"chunk_id": "c0", "document_id": "d1", "source": "a.pdf", "page": 1, "text": "A"}]
        vecs = _make_normalized_vectors([[1, 0, 0]])
        store.add_chunks(chunks, vecs)
        store.save()
        assert idx_path.exists()

        store.clear(remove_files=True)
        assert store.is_empty
        assert not idx_path.exists()

        new_chunks = [{"chunk_id": "c1", "document_id": "d2", "source": "b.pdf", "page": 1, "text": "B"}]
        store.rebuild(new_chunks, _make_normalized_vectors([[0, 1, 0]]))
        assert store.size == 1
        assert store.has_document("d2")


class TestSemanticRetriever:
    def test_empty_index_handled_gracefully(self) -> None:
        embedder = EmbeddingGenerator(model=FakeSentenceTransformer(dim=4))
        store = FaissVectorStore(dimension=4)
        retriever = SemanticRetriever(embedder=embedder, vector_store=store)

        res = retriever.retrieve("What is RAG?", top_k=5)
        assert not res.has_results
        assert res.results == []
        assert res.total_candidates_searched == 0

    def test_top_k_exceeds_index_size_and_threshold_filtering(self) -> None:
        class FixedQueryModel(FakeSentenceTransformer):
            def encode(self, sentences, **kwargs):
                return np.array([[1.0, 0.0, 0.0, 0.0] for _ in sentences], dtype=np.float32)

        embedder = EmbeddingGenerator(model=FixedQueryModel(dim=4))
        store = FaissVectorStore(dimension=4)
        chunks = [
            {"chunk_id": "c1", "document_id": "d1", "source": "a.pdf", "page": 1, "text": "High match"},
            {"chunk_id": "c2", "document_id": "d1", "source": "a.pdf", "page": 2, "text": "Low match"},
        ]
        vecs = _make_normalized_vectors([[1, 0, 0, 0], [0, 1, 0, 0]])
        store.add_chunks(chunks, vecs)

        retriever = SemanticRetriever(embedder=embedder, vector_store=store)
        res = retriever.retrieve("query", top_k=10, similarity_threshold=0.5)
        assert len(res.results) == 1
        assert res.results[0]["chunk_id"] == "c1"
        assert res.filtered_below_threshold == 1

    def test_hybrid_rerank_boosts_exact_keyword_match(self) -> None:
        class FixedModel(FakeSentenceTransformer):
            def encode(self, sentences, **kwargs):
                return np.array([[1.0, 0.0, 0.0, 0.0] for _ in sentences], dtype=np.float32)

        embedder = EmbeddingGenerator(model=FixedModel(dim=4))
        store = FaissVectorStore(dimension=4)
        chunks = [
            {"chunk_id": "c1", "document_id": "d1", "source": "a.pdf", "page": 1, "text": "General background notes."},
            {"chunk_id": "c2", "document_id": "d1", "source": "a.pdf", "page": 2, "text": "QR code vaccination record."},
        ]
        vecs = _make_normalized_vectors([[1.0, 0.0, 0.0, 0.0], [0.99, 0.1, 0.0, 0.0]])
        store.add_chunks(chunks, vecs)

        retriever = SemanticRetriever(embedder=embedder, vector_store=store, default_use_hybrid=True)
        res = retriever.retrieve("QR code vaccination", top_k=2, similarity_threshold=0.2)
        assert res.results[0]["chunk_id"] == "c2"
        assert "hybrid_score" in res.results[0]


@pytest.mark.parametrize("query, hybrid, threshold, expected", [
    ("is there weight tracking option", True, 0.20, True),
    ("is there weight tracking and growth option", True, 0.20, True),
    ("is there sleep tracking option", True, 0.20, False),
    ("weight tracking", False, 0.20, False),
    ("weight tracking", True, 0.30, False),
])
def test_borderline_keyword_match(query, hybrid, threshold, expected):
    from unittest.mock import Mock

    store = Mock(is_empty=False, size=1, chunks=[])
    store.search.return_value = [{"chunk_id": "c1", "rank": 1, "score": 0.1948, "text": "5. Weight & Growth Tracking"}]
    result = SemanticRetriever(Mock(), store).retrieve(
        query, use_hybrid=hybrid, similarity_threshold=threshold
    )
    assert result.has_results is expected
    assert result.filtered_below_threshold == int(not expected)
