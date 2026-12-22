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
from src.contents import lookup
from src.query_understanding import route
from dataclasses import asdict
from uuid import uuid4
from src.answering import (
    GUIDANCE,
    PAGE,
    classify,
    contextualize,
    document_scope,
    evidence_warnings,
    excerpts,
)
from src.prompt_builder import SYSTEM_GROUNDING_INSTRUCTIONS
from src.chunker import chunk_documents, get_tokenizer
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


def failure_status(exc):
    return (
        "timeout"
        if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower()
        else "provider_error"
    )


def provider_message(status):
    return (
        "The model timed out. Try again."
        if status == "timeout"
        else "The model could not finish the answer. Check provider access or retry."
    )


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
        self.embedder = embedder or EmbeddingGenerator(model_name=self.config.embedding_model_name)

        if vector_store is not None:
            self.vector_store = vector_store
        elif (
            auto_load_storage
            and self.config.vector_index_path.exists()
            and self.config.chunks_metadata_path.exists()
        ):
            self.vector_store = FaissVectorStore.load(
                index_path=self.config.vector_index_path,
                metadata_path=self.config.chunks_metadata_path,
                expected_dimension=self.config.embedding_dimension,
            )
            if (
                self.vector_store.model_name is None
                and self.config.embedding_model_name != "sentence-transformers/all-MiniLM-L6-v2"
            ):
                raise ValueError("Legacy model identity unknown. Rebuild from originals.")
            if self.vector_store.model_name not in (None, self.config.embedding_model_name):
                raise ValueError("Embedding model changed. Rebuild from original PDFs.")
        elif auto_load_storage and (
            self.config.chunks_metadata_path.exists() or self.config.vector_index_path.exists()
        ):
            raise ValueError("Incomplete index. Restore a matching snapshot.")
        else:
            self.vector_store = FaissVectorStore(
                dimension=self.config.embedding_dimension,
                index_path=self.config.vector_index_path,
                metadata_path=self.config.chunks_metadata_path,
            )

        self.vector_store.model_name = self.config.embedding_model_name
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
        self.cloud_allowed = False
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
        ocr_language: str = "",
        tables: bool = False,
        layout: bool = False,
    ) -> dict[str, Any]:
        """
        Execute the full Document Indexing Pipeline:
        PDF Loading -> Text Cleaning -> Chunking -> Embedding -> FAISS Storage -> Save.
        """
        start = time.perf_counter()

        eff_chunk_size = chunk_size if chunk_size is not None else self.config.chunk_size
        eff_overlap = chunk_overlap if chunk_overlap is not None else self.config.chunk_overlap
        eff_strategy = strategy or self.config.chunking_strategy

        ingestion_report: IngestionReport = load_pdfs(
            sources, ocr_language=ocr_language, tables=tables, layout=layout
        )
        cleaned_records = preprocess_documents(ingestion_report.records)
        chunks = chunk_documents(
            records=cleaned_records,
            chunk_size=eff_chunk_size,
            chunk_overlap=eff_overlap,
            strategy=eff_strategy,
            max_model_tokens=self.config.embedding_max_seq_length,
            tokenizer=get_tokenizer(self.config.embedding_model_name)
            if eff_strategy == "tokens"
            else None,
        )

        pages = {(r["document_id"], r["page"]): r for r in cleaned_records}
        for chunk in chunks:
            record = pages.pop((chunk["document_id"], chunk["page"]), None)
            if record:
                chunk.update(
                    page_text=record["text"],
                    original_text=record.get("original_text", record["text"]),
                    document_title=record.get("metadata", {}).get("title"),
                    blocks=record.get("blocks", []),
                    bookmarks=record.get("bookmarks", []),
                )
        generated = len(chunks)
        if skip_duplicates:
            indexed = self.vector_store.document_ids
            chunks = [c for c in chunks if c["document_id"] not in indexed]
        if chunks:
            from src.document_structure import build

            structure = build(chunks)
            headings = {
                cid: s
                for doc in structure.values()
                for s in doc["sections"]
                if s["method"] == "heading"
                for cid in s["children"]
            }
            active = {}
            for c in chunks:
                doc = c["document_id"]
                if c["chunk_id"] in headings:
                    active[doc] = headings[c["chunk_id"]]
                if doc in active:
                    section = active[doc]
                    c.update(heading=section["heading"], section_id=section["section_id"])
                    if c["chunk_id"] not in section["children"]:
                        candidate = section["heading"] + "\n" + c["text"]
                        if (
                            eff_strategy == "tokens"
                            and len(get_tokenizer(self.config.embedding_model_name).encode(candidate))
                            <= self.config.embedding_max_seq_length - 2
                        ):
                            c["embedding_text"] = candidate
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
            "chunks_generated": generated,
            "chunks_added": add_summary["added"],
            "duplicates_skipped": generated - len(chunks) + add_summary["skipped_duplicates"],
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
        if (
            conversation_history
            and len(scoped) == self.vector_store.size
            and mode != "comparison"
            and (
                mode == "followup"
                or re.search(r"\b(?:remaining|next section|one|ones)\b", question, re.I)
            )
        ):
            prior = next(
                (
                    m.get("route")
                    for m in reversed(conversation_history)
                    if m.get("role") == "assistant" and m.get("route")
                ),
                None,
            )
            if prior and len(prior["documents"]) == 1:
                scoped = [c for c in scoped if c["document_id"] in prior["documents"]]
        if not scoped:
            return (
                RetrievalResult(query=question, mode=mode),
                None,
                "I couldn't find that PDF. Check its filename or upload it first.",
            )
        threshold = (
            self.retriever.default_similarity_threshold
            if similarity_threshold is None
            else similarity_threshold
        )
        broad = mode in ("summary", "comparison", "page") or (mode == "list" and len(scoped) <= 25)
        selected = {c["document_id"] for c in scoped}
        docs = {k: v for k, v in self.vector_store.structure.items() if k in selected}
        plan = route(question, mode, docs, conversation_history)
        if plan.strategy == "abstain":
            return (
                RetrievalResult(query=question, mode="out_of_scope", route=asdict(plan)),
                None,
                "Please ask about the indexed documents.",
            )
        if plan.clarification:
            return (
                RetrievalResult(query=question, mode="clarification", route=asdict(plan)),
                None,
                plan.clarification,
            )
        if plan.strategy == "structure" and threshold <= 1:
            result = RetrievalResult(query=question, mode="structured", route=asdict(plan))
            resolved = lookup(plan, docs, conversation_history, result)
            if resolved:
                result.retrieval_time = time.perf_counter() - start
                return result, *resolved
            if plan.intent == "COUNT":
                return (
                    result,
                    None,
                    "I couldn't verify a count. Specify the PDF and the type of entries to count.",
                )
            if plan.intent == "ENUMERATION":
                mode, broad = "list", True
        if plan.strategy == "split":
            retrieval_result = RetrievalResult(query=question, mode="question", route=asdict(plan))
            parts = [x.strip() for x in question.split("?") if x.strip()][:4]
            groups = [
                self.retriever.retrieve(
                    query=x,
                    top_k=top_k,
                    document_ids=selected,
                    similarity_threshold=threshold,
                    use_hybrid=use_hybrid,
                    rerank=rerank,
                ).results
                for x in parts
            ]
            from itertools import zip_longest

            deduped_chunks = _deduplicate_chunks([c for row in zip_longest(*groups) for c in row if c])
            retrieval_result.results = deduped_chunks
            retrieval_result.retrieval_time = time.perf_counter() - start
            if not all(groups):
                retrieval_result.coverage_note = "Some subquestions had no supporting passages."
        elif broad and threshold <= 1:
            retrieval_result = RetrievalResult(query=question, mode=mode)
            if mode == "page":
                page = int(PAGE.search(question)[1])
                if "printed page" in question.lower():
                    scoped = [c for c in scoped if c.get("page_label") == str(page)]
                else:
                    scoped = [c for c in scoped if c["page"] == page]
                if not scoped:
                    return retrieval_result, None, f"I couldn't find page {page} in the selected PDFs."
            if mode == "comparison" and len({c["document_id"] for c in scoped}) < 2:
                return (
                    retrieval_result,
                    None,
                    "Please provide at least two indexed PDFs for a comparison.",
                )
            budget = 4 * (self._effective_context_window() - self.config.max_tokens - 512)
            if mode == "comparison" and sum(len(c["text"]) + 360 for c in scoped) > budget:
                from src.summary import section_excerpts
                from src.answering import balanced

                subsets = [[c for c in scoped if c["document_id"] == doc] for doc in docs]
                deduped_chunks = balanced(
                    [
                        hit
                        for subset in subsets
                        for hit in section_excerpts(subset, budget // max(1, len(docs)), question)
                    ]
                )
            elif (
                mode == "summary"
                and len(scoped) > 12
                and sum(len(c["text"]) + 360 for c in scoped) > budget
            ):
                from src.summary import section_excerpts

                deduped_chunks = section_excerpts(scoped, budget, question)
                retrieval_result.coverage_note = (
                    "Section excerpts were combined under the context limit."
                )
            else:
                deduped_chunks = excerpts(scoped, budget, question, comparison=mode == "comparison")
            if mode == "list":
                retrieval_result.status = "partial"
                retrieval_result.coverage_note = (
                    "No validated list was found. These are examples from the available text."
                )
            retrieval_result.results = deduped_chunks
            retrieval_result.total_candidates_searched = len(scoped)
            retrieval_result.retrieval_time = time.perf_counter() - start
        else:
            restrict = len(scoped) < self.vector_store.size
            eff_top_k = max(top_k or self.config.top_k, 20) if mode == "list" else top_k
            retrieval_result = self.retriever.retrieve(
                query=retrieval_query,
                top_k=eff_top_k,
                document_ids={c["document_id"] for c in scoped} if restrict else None,
                similarity_threshold=similarity_threshold,
                use_hybrid=use_hybrid,
                rerank=rerank,
            )
            retrieval_result.mode = mode
            retrieval_result.route = asdict(plan)
            if not retrieval_result.has_results and use_hybrid is not False and threshold <= 0.20:
                # A bounded exact-heading recovery. Never accept one common term.
                from src.hybrid import terms

                topic = set(terms(plan.normalized))
                if len(topic) >= 2:
                    by_id = {c["chunk_id"]: c for c in scoped}
                    for doc in docs.values():
                        for section in doc["sections"]:
                            if topic.issubset(terms(section["heading"])):
                                children = [by_id[cid] for cid in section["children"] if cid in by_id]
                                if children:
                                    retrieval_result.results.append(
                                        dict(
                                            children[0],
                                            keyword_fallback=True,
                                            heading=section["heading"],
                                            text=section["original_text"],
                                        )
                                    )
                                if len(retrieval_result.results) >= 3:
                                    break
                        if len(retrieval_result.results) >= 3:
                            break
            if not retrieval_result.has_results:
                return retrieval_result, None, INSUFFICIENT_CONTEXT_RESPONSE
            deduped_chunks = _deduplicate_chunks(retrieval_result.results)
        retrieval_result.route = asdict(plan)
        if not deduped_chunks:
            return retrieval_result, None, INSUFFICIENT_CONTEXT_RESPONSE
        guidance = (
            GUIDANCE[mode] + " Use history only to interpret the question. Cite each factual sentence."
        )
        if plan.intent == "MULTI_PART":
            guidance += " Address each part separately. State which parts lack evidence."
        if mode == "followup":
            # Keep assistant-derived text in the untrusted history, never in system instructions.
            guidance += " For ordinal references use the corresponding item from the latest list."
        built_prompt = build_rag_prompt(
            question=question,
            retrieved_chunks=deduped_chunks,
            system_instructions=SYSTEM_GROUNDING_INSTRUCTIONS + " " + guidance,
            conversation_history=conversation_history if mode == "followup" else None,
            context_window_tokens=self._effective_context_window(),
            reserved_output_tokens=self.config.max_tokens,
        )

        if not built_prompt.included_sources:
            return retrieval_result, None, INSUFFICIENT_CONTEXT_RESPONSE

        if broad:
            included = built_prompt.included_sources
            if mode == "comparison" and {c["document_id"] for c in included} != selected:
                return (
                    retrieval_result,
                    None,
                    "The PDFs won't fit together. Try comparing shorter sections.",
                )
            if built_prompt.truncated_chunks or any(c.get("shortened") for c in deduped_chunks):
                retrieval_result.coverage_note = (
                    f"Context limit reached. Used excerpts from {len(included)} of {len(scoped)} passages. "
                    "Some details may be missing."
                )
        if not getattr(self, "cloud_allowed", True) and getattr(self.generator, "provider_name", "") in (
            "gemini",
            "openai",
        ):
            retrieval_result.status = "consent_required"
            return (
                retrieval_result,
                None,
                "Enable cloud processing in the sidebar or select a local model.",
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

        check_start = time.perf_counter()
        warnings = (
            evidence_warnings(answer, built_prompt, retrieval_result.mode)
            if built_prompt and not error
            else []
        )
        if invalid_cited_ids:
            answer = re.sub(
                r"\[(S\d+(?:\s*,\s*S\d+)*)\]",
                lambda m: (
                    "[" + ", ".join(i for i in re.findall(r"S\d+", m[1]) if i in valid_ids) + "]"
                    if any(i in valid_ids for i in re.findall(r"S\d+", m[1]))
                    else ""
                ),
                answer,
            )
        if (warnings or invalid_cited_ids) and not error:
            retrieval_result.status = "needs_review"
            if retrieval_result.mode != "structured":
                # Retain the draft in the streaming transport only. On completion
                # flag unsupported fragments before showing the saved answer.
                answer = (
                    "Partial answer. Check the flagged statements against the linked passages.\n\n"
                    + answer
                )
        if (
            generation_time
            and not error
            and not valid_cited_ids
            and re.search(
                r"could not be found|couldn't find|insufficient information|do not establish",
                answer,
                re.I,
            )
        ):
            retrieval_result.status = "insufficient"
            answer = (
                "I could not verify this from the retrieved passages. Try specifying a section or page."
            )
            sufficient_context = False
        return {
            "question": question,
            "question_type": retrieval_result.mode,
            "route": retrieval_result.route,
            "identifiers": retrieval_result.identifiers,
            "status": retrieval_result.status
            or ("provider_error" if error else "answered" if sufficient_context else "insufficient"),
            "diagnostics": {
                "request_id": uuid4().hex,
                "candidates": retrieval_result.total_candidates_searched,
                "context_chars": sum(len(s["text"]) for s in retrieved_sources),
                "provider_called": generation_time > 0,
                "cache_hits": getattr(getattr(self, "embedder", None), "cache_hits", 0),
                "cache_misses": getattr(getattr(self, "embedder", None), "cache_misses", 0),
                "verification_ms": round((time.perf_counter() - check_start) * 1000, 3),
                "fallback": any(c.get("keyword_fallback") for c in retrieval_result.results),
                "ranking": [
                    {
                        k: c[k]
                        for k in (
                            "rank",
                            "original_score",
                            "corrected_score",
                            "bm25_score",
                            "hybrid_score",
                            "rerank_score",
                            "score",
                        )
                        if k in c
                    }
                    for c in retrieval_result.results[:20]
                ],
                "checks": "flagged" if warnings or invalid_cited_ids else "no flags",
                "retrieval_ms": round(retrieval_result.retrieval_time * 1000, 2),
            },
            "coverage_note": retrieval_result.coverage_note,
            "evidence_warnings": warnings,
            "answer": answer,
            "sources": retrieved_sources,
            "cited_sources": cited_sources,
            "cited_source_ids": valid_cited_ids,
            "invalid_citations": invalid_cited_ids,
            "sufficient_context": sufficient_context and not error,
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
        if len(question or "") > 4000:
            raise ValueError("Question exceeds 4000 characters.")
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
                sufficient_context=built_prompt is not None and retrieval_result.mode == "structured",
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
            if not isinstance(gen_result.text, str) or not gen_result.text.strip():
                raise LLMError("Empty response")
            generation_time = time.perf_counter() - gen_start
            total_time = time.perf_counter() - total_start
            result = self._finalize_result(
                question=question,
                answer=gen_result.text,
                retrieval_result=retrieval_result,
                built_prompt=built_prompt,
                generation_time=generation_time,
                total_time=total_time,
                sufficient_context=True,
            )
            result["diagnostics"].update(
                prompt_tokens=getattr(gen_result, "prompt_tokens", None),
                completion_tokens=getattr(gen_result, "completion_tokens", None),
            )
            return result
        except (
            LLMError,
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
            IndexError,
            TimeoutError,
        ) as exc:
            generation_time = time.perf_counter() - gen_start
            total_time = time.perf_counter() - total_start
            logger.error("Generation failed (%s)", type(exc).__name__)
            retrieval_result.status = failure_status(exc)
            return self._finalize_result(
                question=question,
                answer=provider_message(retrieval_result.status),
                retrieval_result=retrieval_result,
                built_prompt=built_prompt,
                generation_time=generation_time,
                total_time=total_time,
                sufficient_context=True,
                error=retrieval_result.status,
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
        if len(question or "") > 4000:
            raise ValueError("Question exceeds 4000 characters.")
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
                    sufficient_context=built_prompt is not None
                    and retrieval_result.mode == "structured",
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
            ttft = None
            gen_start = time.perf_counter()
            err_msg: str | None = None
            try:
                for token in self.generator.stream(
                    messages=built_prompt.messages,
                    temperature=eff_temp,
                    top_p=self.config.top_p,
                    max_tokens=eff_max_tokens,
                ):
                    if not isinstance(token, str):
                        raise LLMError("Invalid response")
                    if ttft is None and token:
                        ttft = time.perf_counter() - total_start
                    tokens.append(token)
                    yield token
                if not "".join(tokens).strip():
                    raise LLMError("Empty response")
            except (
                LLMError,
                ValueError,
                TypeError,
                AttributeError,
                KeyError,
                IndexError,
                TimeoutError,
            ) as exc:
                err_msg = retrieval_result.status = failure_status(exc)
                fallback = "\n\n" + provider_message(err_msg)
                tokens.clear()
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

                result_holder["diagnostics"]["first_token_seconds"] = ttft

        return _token_iter(), result_holder
