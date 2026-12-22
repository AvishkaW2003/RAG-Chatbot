"""
RAG evaluation module covering retrieval quality, generation checks, and latency.

Retrieval Metrics (evaluated at cutoff K):
- Precision@K: Fraction of top-K retrieved items that are relevant.
- Recall@K: Fraction of all relevant items that appear in the top-K results.
- Hit Rate@K: 1.0 if at least one relevant item appears in top-K, else 0.0.
- Mean Reciprocal Rank (MRR): Average of 1 / rank_of_first_relevant_item.

Generation Metrics (local, reproducible heuristics + optional semantic similarity):
- Faithfulness (context grounding): Token overlap / support of answer claims by retrieved context.
- Answer Relevance: Semantic or lexical alignment between question and generated answer.
- Answer Correctness: Token F1 (and optional embedding cosine similarity) against reference answer.
- Citation Correctness: Checks that cited source IDs are valid, expected sources are cited,
  and unanswerable questions properly abstain.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_ABSTENTION_PHRASES = (
    "could not be found",
    "not found in the uploaded documents",
    "insufficient",
    "does not contain",
    "not mentioned in the",
    "no information",
)


def _tokenize_norm(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def ndcg_at_k(ids, relevant, k):
    from math import log2
    ideal = sum(1/log2(i+2) for i in range(min(k,len(relevant))))
    seen = set()
    score = 0.
    for i, key in enumerate(ids[:k]):
        if key in relevant and key not in seen:
            score += 1/log2(i+2)
        seen.add(key)
    return score/ideal if ideal else 0.


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of top-K retrieved items that are relevant."""
    if k <= 0:
        return 0.0
    top_k = list(retrieved_ids[:k])
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant_ids)
    return hits / len(top_k)


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of ground-truth relevant items present in top-K retrieved items."""
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = set(retrieved_ids[:k])
    hits = len(top_k & relevant_ids)
    return hits / len(relevant_ids)


def hit_rate_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """1.0 if at least one relevant item appears in top-K, otherwise 0.0."""
    if not relevant_ids or k <= 0:
        return 0.0
    return 1.0 if any(item in relevant_ids for item in retrieved_ids[:k]) else 0.0


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: set[str]) -> float:
    """Reciprocal rank (1 / 1-based rank) of the first relevant retrieved item."""
    if not relevant_ids:
        return 0.0
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant_ids:
            return 1.0 / rank
    return 0.0


def token_f1(prediction: str, reference: str) -> float:
    """Compute token-level F1 score between predicted answer and reference answer."""
    pred_tokens = _tokenize_norm(prediction)
    ref_tokens = _tokenize_norm(reference)
    if not pred_tokens or not ref_tokens:
        return 1.0 if not pred_tokens and not ref_tokens else 0.0

    pred_counts: dict[str, int] = {}
    for t in pred_tokens:
        pred_counts[t] = pred_counts.get(t, 0) + 1
    ref_counts: dict[str, int] = {}
    for t in ref_tokens:
        ref_counts[t] = ref_counts.get(t, 0) + 1

    overlap = sum(min(pred_counts[t], ref_counts.get(t, 0)) for t in pred_counts)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return (2 * precision * recall) / (precision + recall)


def faithfulness_lexical_score(answer: str, retrieved_texts: Sequence[str]) -> float:
    """
    Lightweight heuristic measuring what fraction of non-trivial answer tokens
    appear in the retrieved context passages.
    """
    ans_tokens = [t for t in _tokenize_norm(answer) if len(t) > 2]
    if not ans_tokens:
        return 0.0
    context_vocab = set()
    for txt in retrieved_texts:
        context_vocab.update(_tokenize_norm(txt))
    supported = sum(1 for t in ans_tokens if t in context_vocab)
    return supported / len(ans_tokens)


def is_abstention(answer: str) -> bool:
    """Check whether the answer appropriately states insufficient context."""
    lowered = (answer or "").lower()
    return any(phrase in lowered for phrase in _ABSTENTION_PHRASES)


def _match_key(item: dict[str, Any]) -> str:
    """Canonical source+page identifier used when chunk IDs vary across chunk sizes."""
    return f"{item.get('source', '')}::p{item.get('page', '')}"


class RAGEvaluator:
    """
    Runs retrieval-only or end-to-end RAG evaluation over a JSON test dataset
    and computes retrieval, generation, citation, and latency metrics.
    """

    def __init__(self, pipeline: RAGPipeline) -> None:
        self.pipeline = pipeline

    def load_dataset(self, dataset_path: str | Path) -> list[dict[str, Any]]:
        path = Path(dataset_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "questions" in data:
            return list(data["questions"])
        if isinstance(data, list):
            return list(data)
        raise ValueError(f"Unexpected evaluation dataset structure in {path}.")

    def _relevant_keys_for_item(self, item: dict[str, Any]) -> set[str]:
        """Build relevant key set using chunk_ids if provided, otherwise source::page."""
        if item.get("relevant_chunk_ids"):
            return set(str(cid) for cid in item["relevant_chunk_ids"])
        expected_sources = item.get("expected_sources") or []
        relevant_pages = item.get("relevant_pages") or []
        keys: set[str] = set()
        for src in expected_sources:
            if relevant_pages:
                for p in relevant_pages:
                    keys.add(f"{src}::p{p}")
            else:
                keys.add(str(src))
        return keys

    def _retrieved_keys(self, hits: Sequence[dict[str, Any]], item: dict[str, Any]) -> list[str]:
        if item.get("relevant_chunk_ids"):
            return [str(h.get("chunk_id", "")) for h in hits]
        if item.get("relevant_pages"):
            return [_match_key(h) for h in hits]
        return [str(h.get("source", "")) for h in hits]

    def evaluate(
        self,
        dataset: Sequence[dict[str, Any]],
        top_k: int = 5,
        similarity_threshold: float | None = None,
        run_generation: bool = True,
        output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """
        Evaluate the pipeline across all questions in `dataset`.

        Returns a structured summary with per-question breakdowns and aggregate
        averages. Does not fabricate scores; metrics reflect actual execution.
        """
        eval_start = time.perf_counter()
        per_question_results: list[dict[str, Any]] = []

        p_scores: list[float] = []
        r_scores: list[float] = []
        hit_scores: list[float] = []
        mrr_scores: list[float] = []
        ndcg = []

        faithfulness_scores: list[float] = []
        relevance_scores: list[float] = []
        correctness_scores: list[float] = []
        citation_scores: list[float] = []
        abstention_accuracy: list[float] = []

        retrieval_latencies: list[float] = []
        generation_latencies: list[float] = []
        total_latencies: list[float] = []

        for idx, item in enumerate(dataset, start=1):
            question = str(item["question"])
            answerable = bool(item.get("answerable", True))
            reference_answer = str(item.get("reference_answer", ""))
            relevant_keys = self._relevant_keys_for_item(item)

            # Retrieval evaluation
            ret_res = self.pipeline.retriever.retrieve(
                query=question,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
            )
            retrieved_keys = self._retrieved_keys(ret_res.results, item)
            retrieval_latencies.append(ret_res.retrieval_time)

            if answerable and relevant_keys:
                # Deduplicate retrieved keys while preserving rank order when matching at source/page level
                dedup_retrieved: list[str] = []
                for k_val in retrieved_keys:
                    if k_val not in dedup_retrieved:
                        dedup_retrieved.append(k_val)

                p_k = precision_at_k(dedup_retrieved, relevant_keys, top_k)
                r_k = recall_at_k(dedup_retrieved, relevant_keys, top_k)
                hr_k = hit_rate_at_k(dedup_retrieved, relevant_keys, top_k)
                rr = reciprocal_rank(dedup_retrieved, relevant_keys)
                p_scores.append(p_k)
                r_scores.append(r_k)
                hit_scores.append(hr_k)
                mrr_scores.append(rr)
                ndcg.append(ndcg_at_k(dedup_retrieved,relevant_keys,top_k))
            else:
                p_k = r_k = hr_k = rr = None

            entry: dict[str, Any] = {
                "index": idx,
                "question": question,
                "answerable": answerable,
                "retrieval_time": round(ret_res.retrieval_time, 4),
                "retrieved_count": len(ret_res.results),
                "highest_score": ret_res.highest_score,
                "precision_at_k": round(p_k, 4) if p_k is not None else None,
                "recall_at_k": round(r_k, 4) if r_k is not None else None,
                "hit_rate_at_k": round(hr_k, 4) if hr_k is not None else None,
                "reciprocal_rank": round(rr, 4) if rr is not None else None,
            }

            if run_generation:
                rag_out = self.pipeline.ask(
                    question=question,
                    top_k=top_k,
                    similarity_threshold=similarity_threshold,
                )
                ans = rag_out["answer"]
                generation_latencies.append(rag_out["generation_time"])
                total_latencies.append(rag_out["total_time"])

                retrieved_texts = [s["text"] for s in rag_out["sources"]]
                faith = faithfulness_lexical_score(ans, retrieved_texts) if retrieved_texts else 0.0

                # Semantic answer relevance (question <-> answer) & correctness (answer <-> reference)
                try:
                    q_vec = self.pipeline.embedder.embed_query(question)[0]
                    a_vec = self.pipeline.embedder.embed_texts([ans])[0]
                    ans_rel = float(np.clip(np.dot(q_vec, a_vec), -1.0, 1.0))
                except Exception:
                    ans_rel = token_f1(ans, question)

                f1_corr = token_f1(ans, reference_answer) if reference_answer else 0.0

                if answerable:
                    valid_cited_sources = {s.get("source") for s in rag_out["cited_sources"]}
                    expected_sources = set(item.get("expected_sources") or [])
                    has_no_invalid = len(rag_out["invalid_citations"]) == 0
                    matched_expected = (
                        bool(valid_cited_sources & expected_sources)
                        if expected_sources
                        else len(rag_out["cited_sources"]) > 0
                    )
                    cit_ok = 1.0 if (has_no_invalid and matched_expected) else 0.0
                    citation_scores.append(cit_ok)
                else:
                    abstained = 1.0 if is_abstention(ans) else 0.0
                    abstention_accuracy.append(abstained)
                    cit_ok = abstained

                faithfulness_scores.append(faith)
                relevance_scores.append(ans_rel)
                correctness_scores.append(f1_corr)

                entry.update(
                    {
                        "answer": ans,
                        "generation_time": rag_out["generation_time"],
                        "total_time": rag_out["total_time"],
                        "cited_source_ids": rag_out["cited_source_ids"],
                        "invalid_citations": rag_out["invalid_citations"],
                        "faithfulness_lexical": round(faith, 4),
                        "answer_relevance_cosine": round(ans_rel, 4),
                        "answer_correctness_f1": round(f1_corr, 4),
                        "citation_or_abstention_ok": cit_ok,
                        "error": rag_out.get("error"),
                    }
                )

            per_question_results.append(entry)

        def _mean(vals: Sequence[float]) -> float | None:
            return round(float(sum(vals) / len(vals)), 4) if vals else None

        summary = {
            "top_k": top_k,
            "total_questions": len(dataset),
            "answerable_questions": sum(1 for d in dataset if d.get("answerable", True)),
            "unanswerable_questions": sum(1 for d in dataset if not d.get("answerable", True)),
            "run_generation": run_generation,
            "indexing_stats": self.pipeline.last_indexing_stats,
            "retrieval_metrics": {
                "mean_precision_at_k": _mean(p_scores),
                "mean_recall_at_k": _mean(r_scores),
                "hit_rate_at_k": _mean(hit_scores),
                "mrr": _mean(mrr_scores),
                "ndcg_at_k": _mean(ndcg),
            },
            "generation_metrics": (
                {
                    "mean_faithfulness_lexical": _mean(faithfulness_scores),
                    "mean_answer_relevance_cosine": _mean(relevance_scores),
                    "mean_answer_correctness_f1": _mean(correctness_scores),
                    "citation_correctness_rate": _mean(citation_scores),
                    "unanswerable_abstention_rate": _mean(abstention_accuracy),
                }
                if run_generation
                else None
            ),
            "latency_metrics": {
                "mean_retrieval_time_sec": _mean(retrieval_latencies),
                "mean_generation_time_sec": _mean(generation_latencies),
                "mean_total_time_sec": _mean(total_latencies),
                "evaluation_duration_sec": round(time.perf_counter() - eval_start, 4),
            },
            "results": per_question_results,
        }

        if output_path is not None:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            logger.info("Saved evaluation results to %s", out_file)

        return summary
