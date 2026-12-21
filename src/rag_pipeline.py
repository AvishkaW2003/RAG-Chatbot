"""
End-to-end Retrieval-Augmented Generation (RAG) pipeline orchestrator.

Connects:
1. Indexing pipeline: PDF loading -> text preprocessing -> chunking ->
   embedding generation -> FAISS storage -> persistence.
2. Question-answering pipeline: Query -> semantic retrieval -> relevance check ->
   prompt augmentation -> LLM generation -> citation validation -> structured output.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Literal, Sequence

from config import AppConfig, get_config
from src.answering import GUIDANCE, PAGE, classify, contextualize, contents_entry, document_scope, evidence_warnings, excerpts
from src.prompt_builder import SYSTEM_GROUNDING_INSTRUCTIONS
from src.chunker import chunk_documents
from src.document_loader import IngestionReport, load_pdfs
from src.embeddings import EmbeddingGenerator
from src.generator import BaseLLMGenerator, LLMError, create_generator
from src.preprocessing import preprocess_documents
from src.prompt_builder import (
    BuiltPrompt,
    build_rag_prompt,
    extract_cited_source_ids,
)
from src.retriever import RetrievalResult, SemanticRetriever
from src.vector_store import FaissVectorStore

logger = logging.getLogger(__name__)

INSUFFICIENT_CONTEXT_RESPONSE = (
    "I couldn't find enough information in the uploaded PDFs to confirm that. "
    "Try naming the document or section you mean."
)
EMPTY_INDEX_RESPONSE = (
    "No documents are currently indexed in the knowledge base. "
    "Please upload and process one or more PDF documents first."
)

_OVERVIEW_QUERY_RE = re.compile(
    r"\b(about\s+(the\s+|this\s+)?(pdf|docum[e]?nt|file|doc|book|upload)|"
    r"what\s+is\s+(this|the)\s+(pdf|docum[e]?nt|file|book)\s*(about)?|"
    r"(topic|theme|subject|purpose|contents?|overview|main\s+idea|summary)\s+(of\s+)?(the\s+|this\s+)?(pdf|docum[e]?nt|file|book)?|"
    r"summari[sz]e|tell\s+me\s+about\s+(the\s+|this\s+)?(pdf|docum[e]?nt|file|book))\b",
    re.IGNORECASE,
)

_GREETING_RE = re.compile(
    r"^\s*(hi+|hello+|hey+|good\s+(morning|afternoon|evening))\s*[!?.]*\s*$",
    re.IGNORECASE,
)

def _contextualize_retrieval_query(question, conversation_history):
    if classify(question, conversation_history, _OVERVIEW_QUERY_RE) == "followup":
        return contextualize(question, conversation_history)
    return question


def _deduplicate_chunks(chunks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate or near-identical chunks while preserving rank order."""
    seen_ids: set[str] = set()
    seen_prefixes: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for chunk in chunks:
        cid = str(chunk.get("chunk_id", ""))
        norm_text = " ".join(str(chunk.get("text", "")).lower().split())
        sig = norm_text[:160]
        if (cid and cid in seen_ids) or (sig and sig in seen_prefixes):
            continue
        if cid:
            seen_ids.add(cid)
        if sig:
            seen_prefixes.add(sig)
        deduped.append(dict(chunk))
    return deduped


class RAGPipeline:
    """Complete modular RAG pipeline coordinating indexing and question answering."""

    def __init__(
        self,
        config: AppConfig | None = None,
        embedder: EmbeddingGenerator | None = None,
        vector_store: FaissVectorStore | None = None,
        generator: BaseLLMGenerator | None = None,
        auto_load_storage: bool = True,
    ) -> None:
        self.config = config or get_config()
        self.embedder = embedder or EmbeddingGenerator(
            model_name=self.config.embedding_model_name
        )

        if vector_store is not None:
            self.vector_store = vector_store
        elif (
            auto_load_storage
            and self.config.vector_index_path.exists()
            and self.config.chunks_metadata_path.exists()
        ):
            try:
                self.vector_store = FaissVectorStore.load(
                    index_path=self.config.vector_index_path,
                    metadata_path=self.config.chunks_metadata_path,
                    expected_dimension=self.config.embedding_dimension,
                )
            except Exception as exc:
                logger.warning("Could not reload existing vector store (%s); creating empty store.", exc)
                self.vector_store = FaissVectorStore(
                    dimension=self.config.embedding_dimension,
                    index_path=self.config.vector_index_path,
                    metadata_path=self.config.chunks_metadata_path,
                )
        else:
            self.vector_store = FaissVectorStore(
                dimension=self.config.embedding_dimension,
                index_path=self.config.vector_index_path,
                metadata_path=self.config.chunks_metadata_path,
            )

        default_model = (
            self.config.ollama_model
            if self.config.llm_provider == "ollama"
            else (
                self.config.gemini_model
                if self.config.llm_provider == "gemini"
                else self.config.openai_model
            )
        )
        default_timeout = (
            self.config.gemini_timeout
            if self.config.llm_provider == "gemini"
            else self.config.ollama_timeout
        )
        self.generator = generator or create_generator(
            provider=self.config.llm_provider,
            model=default_model,
            ollama_base_url=self.config.ollama_base_url,
            timeout=default_timeout,
        )

        self.retriever = SemanticRetriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            default_top_k=self.config.top_k,
            default_similarity_threshold=self.config.similarity_threshold,
        )
        self.last_indexing_stats: dict[str, Any] = {}

    def set_generator(
        self,
        provider: str,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        """Switch the active LLM generator provider or model at runtime."""
        normalized = provider.strip().lower()
        self.generator = create_generator(
            provider=normalized,
            model=model,
            ollama_base_url=self.config.ollama_base_url,
            timeout=(
                self.config.gemini_timeout if normalized == "gemini" else self.config.ollama_timeout
            ),
            gemini_api_key=api_key if normalized == "gemini" else None,
            openai_api_key=api_key if normalized == "openai" else None,
        )

    def index_pdfs(
        self,
        sources: Sequence[str | Path | BinaryIO],
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        strategy: Literal["tokens", "words"] | None = None,
        save_to_disk: bool = True,
        skip_duplicates: bool = True,
        ocr_language: str = '', tables: bool = False,
    ) -> dict[str, Any]:
        """
        Execute the full Document Indexing Pipeline:
        PDF Loading -> Text Cleaning -> Chunking -> Embedding -> FAISS Storage -> Save.
        """
        start = time.perf_counter()

        eff_chunk_size = chunk_size if chunk_size is not None else self.config.chunk_size
        eff_overlap = chunk_overlap if chunk_overlap is not None else self.config.chunk_overlap
        eff_strategy = strategy or self.config.chunking_strategy

        ingestion_report: IngestionReport = load_pdfs(sources, ocr_language=ocr_language, tables=tables)
        cleaned_records = preprocess_documents(ingestion_report.records)
        chunks = chunk_documents(
            records=cleaned_records,
            chunk_size=eff_chunk_size,
            chunk_overlap=eff_overlap,
            strategy=eff_strategy,
            max_model_tokens=self.config.embedding_max_seq_length,
        )

        if chunks:
            embeddings = self.embedder.embed_chunks(chunks)
            add_summary = self.vector_store.add_chunks(
                chunks=chunks,
                embeddings=embeddings,
                skip_duplicates=skip_duplicates,
            )
            if save_to_disk and add_summary["added"] > 0:
                self.vector_store.save()
        else:
            add_summary = {"added": 0, "skipped_duplicates": 0, "total": self.vector_store.size}

        indexing_time = time.perf_counter() - start
        stats = {
            "ingestion": ingestion_report.summary(),
            "cleaned_pages": len(cleaned_records),
            "chunks_generated": len(chunks),
            "chunks_added": add_summary["added"],
            "duplicates_skipped": add_summary["skipped_duplicates"],
            "total_stored_vectors": add_summary["total"],
            "embedding_dimension": self.vector_store.dimension,
            "indexing_time": round(indexing_time, 4),
        }
        self.last_indexing_stats = stats
        logger.info(
            "Indexing complete in %.3fs: added %d chunks (total=%d).",
            indexing_time,
            add_summary["added"],
            add_summary["total"],
        )
        return stats

    def clear_knowledge_base(self) -> None:
        """Clear all indexed vectors, chunk metadata, and persisted storage files."""
        self.vector_store.clear(remove_files=True)
        self.last_indexing_stats = {}

    def _effective_context_window(self) -> int:
        provider = getattr(self.generator, "provider_name", "ollama")
        if provider == "gemini":
            return max(self.config.context_window_tokens, 32768)
        if provider == "openai":
            return max(self.config.context_window_tokens, 16384)
        return self.config.context_window_tokens

    def _prepare_prompt_for_question(
        self,
        question: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        conversation_history: Sequence[dict[str, str]] | None = None,
        use_hybrid: bool | None = None,
        rerank: bool = False,
    ) -> tuple[RetrievalResult, BuiltPrompt | None, str | None]:
        """
        Run retrieval and construct the augmented prompt if sufficient context exists.

        Returns:
            (retrieval_result, built_prompt_or_None, early_fallback_answer_or_None)
        """
        if self.vector_store.is_empty:
            empty_res = RetrievalResult(query=question)
            return empty_res, None, EMPTY_INDEX_RESPONSE

        if _GREETING_RE.match(question):
            stats = self.vector_store.get_stats()
            sources = ", ".join(stats.get("unique_sources") or []) or "your uploaded PDFs"
            greeting_reply = (
                f"Hello! Your knowledge base currently has **{stats['total_chunks']}** indexed "
                f"chunks from: `{sources}`. Ask me any question about their contents!"
            )
            return RetrievalResult(query=question), None, greeting_reply

        start = time.perf_counter()
        mode = classify(question, conversation_history, _OVERVIEW_QUERY_RE)
        retrieval_query = _contextualize_retrieval_query(question, conversation_history)
        scoped = document_scope(question, self.vector_store.chunks)
        if not scoped:
            return RetrievalResult(query=question, mode=mode), None, "I couldn't find that PDF. Check its filename or upload it first."
        threshold = self.retriever.default_similarity_threshold if similarity_threshold is None else similarity_threshold
        broad = mode in ("summary", "comparison", "page") or (mode == "list" and len(scoped) <= 25)
        entry = contents_entry(question, scoped) if not broad and threshold <= 1 else None
        if entry:
            question, passage = entry
            mode = "contents"
            conversation_history = None
            deduped_chunks = [passage]
            retrieval_result = RetrievalResult(query=question, mode=mode, results=deduped_chunks,
                                               total_candidates_searched=len(scoped),
                                               retrieval_time=time.perf_counter() - start)
        elif broad and threshold <= 1:
            retrieval_result = RetrievalResult(query=question, mode=mode)
            if mode == "page":
                page = int(PAGE.search(question)[1])
                scoped = [c for c in scoped if c["page"] == page]
                if not scoped:
                    return retrieval_result, None, f"I couldn't find page {page} in the selected PDFs."
            if mode == "comparison" and len({c["document_id"] for c in scoped}) < 2:
                return retrieval_result, None, "Please provide at least two indexed PDFs for a comparison."
            budget = 4 * (self._effective_context_window() - self.config.max_tokens - 512)
            deduped_chunks = excerpts(scoped, budget, question, comparison=mode == "comparison")
            retrieval_result.results = deduped_chunks
            retrieval_result.total_candidates_searched = len(scoped)
            retrieval_result.retrieval_time = time.perf_counter() - start
        else:
            restrict = len(scoped) < self.vector_store.size
            eff_top_k = max(top_k or self.config.top_k, 20) if mode == "list" else top_k
            retrieval_result = self.retriever.retrieve(
                query=retrieval_query, top_k=eff_top_k,
                document_ids={c["document_id"] for c in scoped} if restrict else None,
                similarity_threshold=similarity_threshold,
                use_hybrid=use_hybrid, rerank=rerank,
            )
            retrieval_result.mode = mode
            if not retrieval_result.has_results:
                return retrieval_result, None, INSUFFICIENT_CONTEXT_RESPONSE
            deduped_chunks = _deduplicate_chunks(retrieval_result.results)
            if mode == "list":
                # Walk contiguous neighbors around list-dense hits (e.g., multi-page TOC/Index)
                # so long numbered lists spanning adjacent chunks are complete.
                pos_by_id = {c.get("chunk_id"): idx for idx, c in enumerate(self.vector_store.chunks)}
                list_item_re = re.compile(
                    r"(?im)^(?:law|rule|chapter|section|part|step|item|\d+[.):]|\*|-|•)\b"
                )
                dense_list_hits = [
                    h for h in deduped_chunks
                    if len(list_item_re.findall(h.get("text", ""))) >= 3
                ]
                anchors = dense_list_hits[:6] if dense_list_hits else deduped_chunks[:4]
                expanded_pool = list(dense_list_hits)
                for hit in anchors:
                    idx = pos_by_id.get(hit.get("chunk_id"))
                    if idx is None:
                        continue
                    doc_id = hit.get("document_id")
                    for step in (-1, 1):
                        for dist in range(1, 8):
                            nb_idx = idx + step * dist
                            if not (0 <= nb_idx < len(self.vector_store.chunks)):
                                break
                            nb = self.vector_store.chunks[nb_idx]
                            if nb.get("document_id") != doc_id:
                                break
                            item_cnt = len(list_item_re.findall(nb.get("text", "")))
                            if dist <= 2 or item_cnt >= 2:
                                expanded_pool.append(dict(nb, score=hit.get("score", 0.0)))
                            if item_cnt < 2 and dist >= 2:
                                break
                expanded_pool.extend(deduped_chunks)
                deduped_chunks = _deduplicate_chunks(expanded_pool)[:30]
                # Present large-document list chunks in natural document order.
                deduped_chunks.sort(key=lambda c: (str(c.get("source", "")), int(c.get("page", 0)), int(c.get("chunk_position", 0))))

        guidance = GUIDANCE[mode] + " Use history only to interpret the question. Cite each factual sentence."
        if mode == "followup":
            # Keep assistant-derived text in the untrusted history, never in system instructions.
            guidance += " For ordinal references use the corresponding item from the latest list."
        built_prompt = build_rag_prompt(
            question=question,
            retrieved_chunks=deduped_chunks,
            system_instructions=SYSTEM_GROUNDING_INSTRUCTIONS + " " + guidance,
            conversation_history=conversation_history,
            context_window_tokens=self._effective_context_window(),
            reserved_output_tokens=self.config.max_tokens,
        )

        if not built_prompt.included_sources:
            return retrieval_result, None, INSUFFICIENT_CONTEXT_RESPONSE

        if broad:
            included = built_prompt.included_sources
            if mode == "comparison" and len({c["document_id"] for c in included}) < 2:
                return retrieval_result, None, "The PDFs won't fit together. Try comparing shorter sections."
            if built_prompt.truncated_chunks or any(c.get("shortened") for c in deduped_chunks):
                retrieval_result.coverage_note = (
                    f"Context limit reached. Used excerpts from {len(included)} of {len(scoped)} passages. "
                    "Some details may be missing."
                )
        return retrieval_result, built_prompt, None

    def _finalize_result(
        self,
        question: str,
        answer: str,
        retrieval_result: RetrievalResult,
        built_prompt: BuiltPrompt | None,
        generation_time: float,
        total_time: float,
        sufficient_context: bool,
        error: str | None = None,
    ) -> dict[str, Any]:
        retrieved_sources = built_prompt.included_sources if built_prompt else []
        valid_ids = set(built_prompt.source_map.keys()) if built_prompt else set()
        valid_cited_ids, invalid_cited_ids = extract_cited_source_ids(answer, valid_ids)

        if invalid_cited_ids:
            logger.warning(
                "Answer cited unknown source identifier(s) %s not present in retrieved set %s.",
                invalid_cited_ids,
                sorted(valid_ids),
            )

        cited_sources = [
            built_prompt.source_map[sid]
            for sid in valid_cited_ids
            if built_prompt and sid in built_prompt.source_map
        ]

        return {
            "question": question,
            "question_type": retrieval_result.mode,
            "coverage_note": retrieval_result.coverage_note,
            "evidence_warnings": evidence_warnings(answer, built_prompt, retrieval_result.mode)
            if built_prompt and not error else [],
            "answer": answer,
            "sources": retrieved_sources,
            "cited_sources": cited_sources,
            "cited_source_ids": valid_cited_ids,
            "invalid_citations": invalid_cited_ids,
            "sufficient_context": sufficient_context,
            "highest_similarity_score": retrieval_result.highest_score,
            "retrieval_time": round(retrieval_result.retrieval_time, 4),
            "generation_time": round(generation_time, 4),
            "total_time": round(total_time, 4),
            "provider": getattr(self.generator, "provider_name", "unknown"),
            "model": getattr(self.generator, "model", "unknown"),
            "error": error,
        }

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        conversation_history: Sequence[dict[str, str]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_hybrid: bool | None = None,
        rerank: bool = False,
    ) -> dict[str, Any]:
        """
        Execute the complete Question Answering pipeline synchronously.
        """
        if not question or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        total_start = time.perf_counter()
        retrieval_result, built_prompt, early_answer = self._prepare_prompt_for_question(
            question=question,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            conversation_history=conversation_history,
            use_hybrid=use_hybrid,
            rerank=rerank,
        )

        if early_answer is not None or built_prompt is None:
            total_time = time.perf_counter() - total_start
            return self._finalize_result(
                question=question,
                answer=early_answer or INSUFFICIENT_CONTEXT_RESPONSE,
                retrieval_result=retrieval_result,
                built_prompt=built_prompt,
                generation_time=0.0,
                total_time=total_time,
                sufficient_context=False,
            )

        eff_temp = self.config.temperature if temperature is None else float(temperature)
        eff_max_tokens = self.config.max_tokens if max_tokens is None else int(max_tokens)
        if retrieval_result.mode in ("list", "summary", "comparison") and max_tokens is None:
            eff_max_tokens = max(eff_max_tokens, 2048)

        gen_start = time.perf_counter()
        try:
            gen_result = self.generator.generate(
                messages=built_prompt.messages,
                temperature=eff_temp,
                top_p=self.config.top_p,
                max_tokens=eff_max_tokens,
            )
            generation_time = time.perf_counter() - gen_start
            total_time = time.perf_counter() - total_start
            return self._finalize_result(
                question=question,
                answer=gen_result.text,
                retrieval_result=retrieval_result,
                built_prompt=built_prompt,
                generation_time=generation_time,
                total_time=total_time,
                sufficient_context=True,
            )
        except LLMError as exc:
            generation_time = time.perf_counter() - gen_start
            total_time = time.perf_counter() - total_start
            logger.error("LLM generation failed: %s", exc)
            return self._finalize_result(
                question=question,
                answer=f"LLM generation error: {exc}",
                retrieval_result=retrieval_result,
                built_prompt=built_prompt,
                generation_time=generation_time,
                total_time=total_time,
                sufficient_context=True,
                error=str(exc),
            )

    def stream_ask(
        self,
        question: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        conversation_history: Sequence[dict[str, str]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_hybrid: bool | None = None,
        rerank: bool = False,
    ) -> tuple[Iterator[str], dict[str, Any]]:
        """
        Stream the LLM response token-by-token while populating a metadata dict
        with final answer, citations, and latency metrics once streaming finishes.
        """
        if not question or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        total_start = time.perf_counter()
        retrieval_result, built_prompt, early_answer = self._prepare_prompt_for_question(
            question=question,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            conversation_history=conversation_history,
            use_hybrid=use_hybrid,
            rerank=rerank,
        )

        result_holder: dict[str, Any] = {}

        if early_answer is not None or built_prompt is None:
            total_time = time.perf_counter() - total_start
            result_holder.update(
                self._finalize_result(
                    question=question,
                    answer=early_answer or INSUFFICIENT_CONTEXT_RESPONSE,
                    retrieval_result=retrieval_result,
                    built_prompt=built_prompt,
                    generation_time=0.0,
                    total_time=total_time,
                    sufficient_context=False,
                )
            )

            def _early_iter() -> Iterator[str]:
                yield result_holder["answer"]

            return _early_iter(), result_holder

        eff_temp = self.config.temperature if temperature is None else float(temperature)
        eff_max_tokens = self.config.max_tokens if max_tokens is None else int(max_tokens)
        if retrieval_result.mode in ("list", "summary", "comparison") and max_tokens is None:
            eff_max_tokens = max(eff_max_tokens, 2048)

        def _token_iter() -> Iterator[str]:
            tokens: list[str] = []
            gen_start = time.perf_counter()
            err_msg: str | None = None
            try:
                for token in self.generator.stream(
                    messages=built_prompt.messages,
                    temperature=eff_temp,
                    top_p=self.config.top_p,
                    max_tokens=eff_max_tokens,
                ):
                    tokens.append(token)
                    yield token
            except LLMError as exc:
                err_msg = str(exc)
                fallback = f"\n\nLLM generation error: {exc}"
                tokens.append(fallback)
                yield fallback
            finally:
                generation_time = time.perf_counter() - gen_start
                total_time = time.perf_counter() - total_start
                full_answer = "".join(tokens).strip()
                result_holder.update(
                    self._finalize_result(
                        question=question,
                        answer=full_answer,
                        retrieval_result=retrieval_result,
                        built_prompt=built_prompt,
                        generation_time=generation_time,
                        total_time=total_time,
                        sufficient_context=True,
                        error=err_msg,
                    )
                )

        return _token_iter(), result_holder
