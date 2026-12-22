"""
Semantic retrieval module.

Encodes a natural-language user query into a normalized dense vector using the
bi-encoder embedding model and retrieves the Top-K most relevant document chunks
from the FAISS vector store, applying optional similarity thresholding.

Note on similarity scores:
Cosine similarity scores range theoretically from -1.0 to +1.0 (for unit-normalized
vectors using inner product). These scores measure geometric alignment in embedding
space and are NOT calibrated probabilities.
"""

from __future__ import annotations

import logging
from src.hybrid import BM25, canonical_query, fuse, load_reranker, rerank_hits, rewrite, terms
import time
import numpy as np
from dataclasses import dataclass, field
from typing import Any

from src.embeddings import EmbeddingGenerator
from src.vector_store import FaissVectorStore

logger = logging.getLogger(__name__)


def _matches_topic(query: str, text: str) -> bool:
    """Require all topic words together, allowing short intervening phrases."""
    topic = set(terms(query))
    if len(topic) < 2:
        return False
    words = terms(text)
    width = len(topic) + 2
    return any(topic.issubset(words[i : i + width]) for i, word in enumerate(words) if word in topic)


def _is_low_info_chunk(text: str) -> bool:
    """Detect tiny header/page-number stubs, index-number lists, or OCR-corrupted fragments."""
    stripped = (text or "").strip()
    if len(stripped) < 20:
        return True
    non_space = [ch for ch in stripped if not ch.isspace()]
    if not non_space:
        return True
    alpha_count = sum(1 for ch in non_space if ch.isalpha())
    return (alpha_count / len(non_space)) < 0.68


@dataclass
class RetrievalResult:
    """Structured output returned by `SemanticRetriever.retrieve`."""

    query: str
    results: list[dict[str, Any]] = field(default_factory=list)
    retrieval_time: float = 0.0
    total_candidates_searched: int = 0
    filtered_below_threshold: int = 0
    highest_score: float | None = None
    mode: str = "question"
    coverage_note: str = ""
    route: dict = field(default_factory=dict)
    status: str = ""
    identifiers: list = field(default_factory=list)

    @property
    def has_results(self) -> bool:
        return len(self.results) > 0


class SemanticRetriever:
    """
    Dense bi-encoder retriever backed by an EmbeddingGenerator and FaissVectorStore.
    """

    def __init__(
        self,
        embedder: EmbeddingGenerator,
        vector_store: FaissVectorStore,
        default_top_k: int = 5,
        default_similarity_threshold: float = 0.20,
        default_use_hybrid: bool = True,
        reranker: Any = None,
        rrf_k: int = 60,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.default_top_k = default_top_k
        self.default_similarity_threshold = default_similarity_threshold
        self.default_use_hybrid = default_use_hybrid
        self.reranker = reranker
        self.rrf_k = rrf_k
        self._indexed_chunks = None
        self._bm25 = None

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        use_hybrid: bool | None = None,
        rerank: bool = False,
        document_ids: set[str] | None = None,
    ) -> RetrievalResult:
        """
        Retrieve up to `top_k` relevant chunks for `query`.

        Handles empty queries, empty indexes, `top_k > index_size`, and
        similarity threshold filtering. Hybrid mode fuses original FAISS and
        expanded BM25 rankings before optional cross-encoder reranking.
        """
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        start = time.perf_counter()
        k = self.default_top_k if top_k is None else int(top_k)
        threshold = (
            self.default_similarity_threshold
            if similarity_threshold is None
            else float(similarity_threshold)
        )
        hybrid_enabled = self.default_use_hybrid if use_hybrid is None else bool(use_hybrid)

        if k <= 0:
            raise ValueError(f"top_k must be positive, got {k}.")

        if self.vector_store.is_empty:
            elapsed = time.perf_counter() - start
            logger.info("Retrieval skipped: vector store is empty.")
            return RetrievalResult(
                query=query,
                results=[],
                retrieval_time=elapsed,
                total_candidates_searched=0,
                filtered_below_threshold=0,
                highest_score=None,
            )

        if document_ids is not None:
            # Restrict both the vocabulary and dense index before ranking.
            store = self.vector_store
            with store._lock:
                selected = [i for i, c in enumerate(store.chunks) if c["document_id"] in document_ids]
                if not selected:
                    return RetrievalResult(query=query)
                if len(selected) != store.size:
                    key = (id(store.chunks), store.size, frozenset(document_ids))
                    if getattr(self, "_scope_key", None) != key:
                        view = FaissVectorStore(store.dimension)
                        view.add_chunks(
                            [store.chunks[i] for i in selected],
                            np.stack([store.index.reconstruct(i) for i in selected]),
                        )
                        self._scope = SemanticRetriever(
                            self.embedder, view, k, threshold, hybrid_enabled, self.reranker, self.rrf_k
                        )
                        self._scope_key = key
                    selected_result = self._scope.retrieve(query, k, threshold, hybrid_enabled, rerank)
                    selected_result.retrieval_time = time.perf_counter() - start
                    return selected_result
                document_ids = None
        query_vec = self.embedder.embed_query(query)
        candidate_k = min(max(k * 3, 15), self.vector_store.size) if hybrid_enabled else k
        pool_size = candidate_k
        raw_hits = self.vector_store.search(query_vec, top_k=pool_size)
        highest_score = raw_hits[0]["score"] if raw_hits else None

        candidates = raw_hits.copy()
        rewritten_query = query
        if hybrid_enabled:
            # FAISS metadata is append-only until clear/rebuild replaces the list.
            chunks = self.vector_store.chunks
            if chunks is not self._indexed_chunks or len(self._bm25.lengths) != len(chunks):
                self._bm25 = BM25(chunks)
                self._indexed_chunks = chunks
            clean_q = canonical_query(query, postings=self._bm25.postings)
            rewritten_query = rewrite(query, postings=self._bm25.postings)
            rankings = [[h["chunk_id"] for h in raw_hits]]
            if clean_q != query:
                # Also search dense space with the typo-corrected/ordinal-expanded query.
                exp_vec = self.embedder.embed_query(clean_q)
                exp_hits = self.vector_store.search(exp_vec, top_k=pool_size)
                rankings.append([h["chunk_id"] for h in exp_hits])
                seen_raw = {h["chunk_id"]: h for h in raw_hits}
                for eh in exp_hits:
                    if eh["chunk_id"] not in seen_raw:
                        seen_raw[eh["chunk_id"]] = dict(eh)
                        candidates.append(seen_raw[eh["chunk_id"]])
                    else:
                        existing = seen_raw[eh["chunk_id"]]
                        existing["original_score"] = existing["score"]
                        existing["score"] = max(existing["score"], eh["score"])
                    seen_raw[eh["chunk_id"]]["corrected_score"] = eh["score"]
            sparse_query = clean_q if clean_q != query else rewritten_query
            sparse = self._bm25.search(sparse_query, pool_size * 2)
            by_id = {h["chunk_id"]: h for h in candidates}
            keyword_ids = []
            for i, score in sparse:
                key = chunks[i]["chunk_id"]
                keyword_ids.append(key)
                if key not in by_id:
                    # Preserve true cosine scores even outside the dense top K.
                    vector = self.vector_store.index.reconstruct(i)
                    hit = dict(chunks[i], score=float(vector @ query_vec.reshape(-1)))
                    candidates.append(hit)
                    by_id[key] = hit
                by_id[key]["bm25_score"] = score
            rankings.append(keyword_ids)
            fused = fuse(rankings, self.rrf_k)
            has_substantive = any(not _is_low_info_chunk(h["text"]) for h in candidates)
            for hit in candidates:
                penalty = 0.05 if (has_substantive and _is_low_info_chunk(hit["text"])) else 0.0
                hit["hybrid_score"] = fused[hit["chunk_id"]] - penalty
            candidates.sort(key=lambda h: h["hybrid_score"], reverse=True)

        filtered_hits = [h for h in candidates if h["score"] >= threshold]
        if hybrid_enabled and 0 < threshold <= 1:
            q_term_set = set(terms(clean_q if clean_q != query else rewritten_query))
            for hit in candidates:
                if hit["score"] >= threshold:
                    continue
                near = hit["score"] >= threshold - 0.02
                # Exact multi-term matches may override the default cutoff.
                exact = threshold <= 0.20 and hit.get("bm25_score", 0) > 0
                if (near or exact) and (
                    _matches_topic(query, hit["text"])
                    or (
                        (rewritten_query != query or clean_q != query)
                        and len(q_term_set) >= 2
                        and q_term_set.issubset(set(terms(hit["text"])))
                        and hit.get("bm25_score", 0) > 0
                    )
                ):
                    hit["keyword_fallback"] = True
            filtered_hits = [
                h for h in candidates if h["score"] >= threshold or h.get("keyword_fallback")
            ]
        dropped = sum(h["score"] < threshold and not h.get("keyword_fallback") for h in raw_hits[:k])
        if rerank and filtered_hits:
            try:
                model = self.reranker if self.reranker is not None else load_reranker()
                filtered_hits = rerank_hits(model, query, filtered_hits[: min(64, max(k, 20))])
            except (RuntimeError, ValueError, ImportError, OSError):
                logger.warning("Reranker unavailable; retaining fused ranking.")

        filtered_hits = filtered_hits[:k]

        # Expand short heading/TOC stubs with their immediately following same-page chunk.
        if self.vector_store.chunks:
            chunk_pos_by_id = {c.get("chunk_id"): idx for idx, c in enumerate(self.vector_store.chunks)}
            all_chunks = self.vector_store.chunks
            for item in filtered_hits:
                if len(item.get("text", "")) < 120:
                    pos = chunk_pos_by_id.get(item.get("chunk_id"))
                    if pos is not None and pos + 1 < len(all_chunks):
                        nxt = all_chunks[pos + 1]
                        if nxt.get("document_id") == item.get("document_id") and nxt.get(
                            "page"
                        ) == item.get("page"):
                            item["text"] = f"{item['text'].rstrip()}\n{nxt['text'].lstrip()}"

        # Re-assign 1-based rank after threshold filtering and reranking
        for rank, item in enumerate(filtered_hits, start=1):
            item["rank"] = rank

        elapsed = time.perf_counter() - start

        logger.info(
            "Retrieved %d chunks (hybrid=%s, dropped %d below threshold=%.3f, top_score=%s) in %.4fs.",
            len(filtered_hits),
            hybrid_enabled,
            dropped,
            threshold,
            f"{highest_score:.4f}" if highest_score is not None else "N/A",
            elapsed,
        )

        return RetrievalResult(
            query=query,
            results=filtered_hits,
            retrieval_time=elapsed,
            total_candidates_searched=self.vector_store.size,
            filtered_below_threshold=dropped,
            highest_score=highest_score,
        )
