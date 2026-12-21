"""
FAISS vector store and chunk metadata persistence module.

Uses `faiss.IndexFlatIP` (exact inner-product search). When stored vectors and
query vectors are L2-normalized to unit length, inner product equals exact
cosine similarity:
    cos(u, v) = (u · v) / (||u||_2 * ||v||_2) = u · v  when ||u||_2 = ||v||_2 = 1.

Maintains a strict 1-to-1 correspondence between FAISS vector IDs (0..N-1) and
entries in the chunk metadata list persisted as JSON.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np

logger = logging.getLogger(__name__)


class VectorStoreError(Exception):
    """Raised when vector store dimensions, persistence, or consistency fail."""


class FaissVectorStore:
    """
    Persistent FAISS IndexFlatIP vector store paired with JSON chunk metadata.
    """

    def __init__(
        self,
        dimension: int = 384,
        index_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
    ) -> None:
        if dimension <= 0:
            raise ValueError(f"Embedding dimension must be positive, got {dimension}.")
        self.dimension = int(dimension)
        self.index_path = Path(index_path) if index_path else None
        self.metadata_path = Path(metadata_path) if metadata_path else None

        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.dimension)
        self.chunks: list[dict[str, Any]] = []
        self._indexed_document_ids: set[str] = set()
        self._indexed_chunk_ids: set[str] = set()
        self._lock = threading.RLock()

    @property
    def size(self) -> int:
        """Total number of vectors / chunks currently stored."""
        return int(self.index.ntotal)

    @property
    def is_empty(self) -> bool:
        return self.size == 0

    @property
    def document_ids(self) -> set[str]:
        return set(self._indexed_document_ids)

    def has_document(self, document_id: str) -> bool:
        """Check whether a document ID has already been indexed."""
        return document_id in self._indexed_document_ids

    def _validate_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2:
            raise VectorStoreError(
                f"Embeddings must be a 2D array (n_chunks, dim), got shape {arr.shape}."
            )
        if arr.shape[1] != self.dimension:
            raise VectorStoreError(
                f"Embedding dimension mismatch: expected {self.dimension}, got {arr.shape[1]}."
            )
        if not np.all(np.isfinite(arr)):
            raise VectorStoreError("Embeddings contain NaN or infinite values.")
        return np.ascontiguousarray(arr, dtype=np.float32)

    def _verify_consistency(self) -> None:
        if self.index.ntotal != len(self.chunks):
            raise VectorStoreError(
                f"Vector store inconsistency detected: FAISS index has {self.index.ntotal} "
                f"vectors, but metadata has {len(self.chunks)} chunks."
            )

    def add_chunks(
        self,
        chunks: Sequence[dict[str, Any]],
        embeddings: np.ndarray,
        skip_duplicates: bool = True,
    ) -> dict[str, int]:
        """
        Add chunk metadata and corresponding embeddings to the FAISS index.

        Args:
            chunks: Sequence of chunk dicts (length N).
            embeddings: Float32 NumPy array of shape (N, dimension).
            skip_duplicates: If True, skip chunks whose `document_id` or `chunk_id`
                is already present in the store.

        Returns:
            Dict with counts: {"added": int, "skipped_duplicates": int, "total": int}.
        """
        with self._lock:
            if len(chunks) != len(embeddings):
                raise VectorStoreError(
                    f"Mismatch between number of chunks ({len(chunks)}) and "
                    f"embeddings ({len(embeddings)})."
                )
            if len(chunks) == 0:
                return {"added": 0, "skipped_duplicates": 0, "total": self.size}

            arr = self._validate_embeddings(embeddings)

            accepted_indices: list[int] = []
            accepted_chunks: list[dict[str, Any]] = []
            skipped = 0

            for idx, chunk in enumerate(chunks):
                doc_id = str(chunk.get("document_id", ""))
                chunk_id = str(chunk.get("chunk_id", ""))
                if skip_duplicates and (
                    (doc_id and doc_id in self._indexed_document_ids)
                    or (chunk_id and chunk_id in self._indexed_chunk_ids)
                ):
                    skipped += 1
                    continue
                accepted_indices.append(idx)
                accepted_chunks.append(dict(chunk))

            if not accepted_chunks:
                logger.info("Skipped %d duplicate chunks; index size remains %d.", skipped, self.size)
                return {"added": 0, "skipped_duplicates": skipped, "total": self.size}

            selected_vectors = np.ascontiguousarray(arr[accepted_indices], dtype=np.float32)
            self.index.add(selected_vectors)
            self.chunks.extend(accepted_chunks)

            for chunk in accepted_chunks:
                if chunk.get("document_id"):
                    self._indexed_document_ids.add(str(chunk["document_id"]))
                if chunk.get("chunk_id"):
                    self._indexed_chunk_ids.add(str(chunk["chunk_id"]))

            self._verify_consistency()
            logger.info(
                "Added %d chunks to FAISS index (skipped %d duplicates, total=%d).",
                len(accepted_chunks),
                skipped,
                self.size,
            )
            return {"added": len(accepted_chunks), "skipped_duplicates": skipped, "total": self.size}

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Search the FAISS IndexFlatIP index for the top-K most similar chunks.

        Handles empty indexes and cases where top_k exceeds index size.
        Returns a list of result dicts sorted in descending order of score.
        """
        with self._lock:
            self._verify_consistency()

            if self.is_empty or top_k <= 0:
                return []

            q = np.asarray(query_embedding, dtype=np.float32)
            if q.ndim == 1:
                q = q.reshape(1, -1)
            q = self._validate_embeddings(q)
            if q.shape[0] != 1:
                raise VectorStoreError(f"Expected a single query vector, got shape {q.shape}.")

            effective_k = min(int(top_k), self.size)
            scores, indices = self.index.search(q, effective_k)

            results: list[dict[str, Any]] = []
            for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
                if idx < 0 or idx >= len(self.chunks):
                    continue
                chunk_meta = dict(self.chunks[idx])
                chunk_meta["score"] = float(score)
                chunk_meta["rank"] = rank
                results.append(chunk_meta)

            results.sort(key=lambda item: item["score"], reverse=True)
            return results

    def remove_document(self, document_id: str) -> int:
        '''Reuse the stored vectors and preserve their alignment with chunks.'''
        with self._lock:
            keep = [i for i, c in enumerate(self.chunks) if c["document_id"] != document_id]
            count = len(self.chunks) - len(keep)
            if count:
                if keep:
                    vectors = np.stack([self.index.reconstruct(i) for i in keep])
                    self.rebuild([self.chunks[i] for i in keep], vectors)
                    if self.index_path and self.metadata_path:
                        self.save()
                else:
                    self.clear()
            return count

    def rebuild(self, chunks: Sequence[dict[str, Any]], embeddings: np.ndarray) -> dict[str, int]:
        """Clear the current index and rebuild it cleanly from scratch."""
        with self._lock:
            self.clear(remove_files=False)
            return self.add_chunks(chunks, embeddings, skip_duplicates=True)

    def clear(self, remove_files: bool = True) -> None:
        """Reset in-memory FAISS index and metadata, optionally deleting persisted files."""
        with self._lock:
            self.index = faiss.IndexFlatIP(self.dimension)
            self.chunks = []
            self._indexed_document_ids = set()
            self._indexed_chunk_ids = set()

            if remove_files:
                for path in (self.index_path, self.metadata_path):
                    if path is not None and path.exists():
                        path.unlink()
                        logger.info("Removed persisted vector store file: %s", path)

            logger.info("Cleared FAISS vector store.")

    def save(
        self,
        index_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
    ) -> tuple[Path, Path]:
        """
        Persist the FAISS index and chunk metadata JSON to disk atomically via
        temporary files so index and metadata never go out of sync on crash.
        """
        with self._lock:
            self._verify_consistency()

            target_index = Path(index_path) if index_path else self.index_path
            target_meta = Path(metadata_path) if metadata_path else self.metadata_path
            if target_index is None or target_meta is None:
                raise VectorStoreError("Both index_path and metadata_path must be specified to save.")

            target_index.parent.mkdir(parents=True, exist_ok=True)
            target_meta.parent.mkdir(parents=True, exist_ok=True)

            tmp_index = target_index.with_suffix(target_index.suffix + ".tmp")
            tmp_meta = target_meta.with_suffix(target_meta.suffix + ".tmp")

            try:
                faiss.write_index(self.index, str(tmp_index))
                payload = {
                    "dimension": self.dimension,
                    "total_chunks": len(self.chunks),
                    "document_ids": sorted(self._indexed_document_ids),
                    "chunks": self.chunks,
                }
                tmp_meta.write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                os.replace(tmp_index, target_index)
                os.replace(tmp_meta, target_meta)
            finally:
                for leftover in (tmp_index, tmp_meta):
                    if leftover.exists():
                        try:
                            leftover.unlink()
                        except OSError:
                            pass

            self.index_path = target_index
            self.metadata_path = target_meta
            logger.info("Saved FAISS index (%d vectors) and metadata to disk.", self.size)
            return target_index, target_meta

    @classmethod
    def load(
        cls,
        index_path: str | Path,
        metadata_path: str | Path,
        expected_dimension: int | None = None,
    ) -> "FaissVectorStore":
        """Reload a persisted FAISS index and its matching chunk metadata."""
        idx_path = Path(index_path)
        meta_path = Path(metadata_path)
        if not idx_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Vector store files not found: index={idx_path.exists()}, metadata={meta_path.exists()}"
            )

        loaded_index = faiss.read_index(str(idx_path))
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))

        dim = int(raw_meta.get("dimension", loaded_index.d))
        if loaded_index.d != dim:
            raise VectorStoreError(
                f"Index dimension ({loaded_index.d}) does not match metadata dimension ({dim})."
            )
        if expected_dimension is not None and dim != expected_dimension:
            raise VectorStoreError(
                f"Loaded dimension ({dim}) does not match expected dimension ({expected_dimension})."
            )

        chunks = list(raw_meta.get("chunks", []))
        if loaded_index.ntotal != len(chunks):
            raise VectorStoreError(
                f"Corrupted store: FAISS index has {loaded_index.ntotal} vectors "
                f"but metadata has {len(chunks)} chunks."
            )

        store = cls(dimension=dim, index_path=idx_path, metadata_path=meta_path)
        store.index = loaded_index
        store.chunks = chunks
        store._indexed_document_ids = {
            str(c["document_id"]) for c in chunks if c.get("document_id")
        }
        store._indexed_chunk_ids = {
            str(c["chunk_id"]) for c in chunks if c.get("chunk_id")
        }
        logger.info("Reloaded FAISS vector store with %d chunks.", store.size)
        return store

    def get_stats(self) -> dict[str, Any]:
        """Return summary statistics about the current vector store."""
        unique_pages = {(c.get("source"), c.get("page")) for c in self.chunks}
        unique_sources = sorted({str(c.get("source")) for c in self.chunks if c.get("source")})
        return {
            "total_vectors": self.size,
            "total_chunks": len(self.chunks),
            "dimension": self.dimension,
            "unique_documents": len(self._indexed_document_ids),
            "unique_sources": unique_sources,
            "unique_pages_indexed": len(unique_pages),
        }
