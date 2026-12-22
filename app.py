"""
Streamlit frontend for the PDF Question Answering Chatbot (RAG).

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import streamlit as st

# Ensure project root is importable regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import configure_logging, get_config
from src.embeddings import EmbeddingGenerator
from src.rag_pipeline import RAGPipeline
from src.document_loader import compute_document_id
from src.workspace import preview, save_chat

from src.privacy import private_config, valid_history
from src.snapshot import revision
from src.vector_store import VectorStoreError
from src.preprocessing import repair_unicode


@st.dialog("Source page")
def show_page(source):
    st.text(f"{source['source']} | Page {source['page']}")
    pipeline = st.session_state.pipeline
    if (
        pipeline.vector_store.revision != revision(pipeline.config.chunks_metadata_path)
        or source["document_id"] not in pipeline.vector_store.document_ids
    ):
        st.warning("This document is no longer available.")
        return
    raw = st.session_state.pdfs.get(source["document_id"])
    if raw:
        try:
            png, highlighted = preview(raw, source["page"], source["text"])
            if not highlighted:
                st.caption("No matching text layer. See the passage below.")
            st.image(png)
        except Exception as exc:
            st.warning(f"Page preview unavailable: {exc}")
    else:
        st.info("Attach the original PDF in the sidebar to preview this page.")
    st.text(source["text"])


def evaluation_panel():
    with st.expander("Evaluation results"):
        report = PROJECT_ROOT / "evaluation/results.json"
        if not report.exists():
            st.caption(
                "Run RAGEvaluator with output_path='evaluation/results.json' to see benchmark scores."
            )
            return
        try:
            data = json.loads(report.read_text(encoding="utf8"))
            st.caption("Saved benchmark report. Results may refer to an earlier index.")
            for section in ("retrieval_metrics", "generation_metrics", "latency_metrics"):
                if data.get(section):
                    st.write(section.replace("_", " ").title())
                    st.table([data[section]])
        except (ValueError, OSError, AttributeError) as exc:
            st.warning(f"Cannot read evaluation report: {exc}")


configure_logging()

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state(cfg) -> None:
    current = st.session_state.get("pipeline")
    if current and (
        current.config.storage_dir != cfg.storage_dir
        or current.vector_store.revision != revision(cfg.chunks_metadata_path)
    ):
        for key in ("pipeline", "chat_history", "latencies", "health", "pdfs", "last_ingestion_report"):
            st.session_state.pop(key, None)
    if "pipeline" not in st.session_state:
        embedder = EmbeddingGenerator(model_name=cfg.embedding_model_name)
        st.session_state.pipeline = RAGPipeline(
            config=cfg,
            embedder=embedder,
            auto_load_storage=True,
        )
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "latencies" not in st.session_state:
        st.session_state.latencies = []
    if "confirm_clear_kb" not in st.session_state:
        st.session_state.confirm_clear_kb = False
    if "last_ingestion_report" not in st.session_state:
        st.session_state.last_ingestion_report = None


def render_source_citations(turn: int, message: dict[str, Any]) -> None:
    """Render cited and retrieved passages with metadata and similarity scores."""
    sources = message.get("sources") or []
    cited_ids = set(message.get("cited_source_ids") or [])
    invalid_citations = message.get("invalid_citations") or []

    if message.get("coverage_note"):
        st.info(message["coverage_note"])
    for warning in message.get("evidence_warnings", []):
        st.warning(warning)
    if invalid_citations:
        st.warning(
            f"Citation validation flagged unverified identifier(s): {', '.join(invalid_citations)}"
        )

    if not sources:
        return

    if len(sources) > 6:
        choices = {s["source_id"]: s for s in sources if s["source_id"] in cited_ids}
        if choices:
            choice = st.selectbox("Open citation", list(choices), key=f"source-{turn}")
            if st.button("View page", key=f"page-{turn}"):
                show_page(choices[choice])
    for source in sources if len(sources) <= 6 else []:
        sid = source["source_id"]
        if sid in cited_ids and st.button(
            f"[{sid}] {source['source']} | p. {source['page']}", key=f"cite-{turn}-{sid}"
        ):
            show_page(source)
    cited_label = f"Cited: {', '.join(sorted(cited_ids))}" if cited_ids else "Retrieved passages"
    with st.expander(f"Sources & Retrieved Passages ({len(sources)} chunks | {cited_label})"):
        for src in sources:
            sid = src.get("source_id", "?")
            is_cited = sid in cited_ids
            badge = "✅ CITED" if is_cited else "Retrieved"
            st.text(
                f"[{sid}] {badge} | {src['source']} | PDF page {src['page']} | {src.get('heading', '')}"
            )
            st.text(src.get("text", ""))
            st.divider()


def main() -> None:
    cfg = get_config()
    auth = os.getenv("RAG_AUTH", "local")
    if auth == "oidc":
        if "is_logged_in" not in st.user:
            st.error("Sign-in is unavailable. Configure the OIDC provider and restart the server.")
            st.stop()
        if not st.user.get("is_logged_in"):
            if st.button("Sign in"):
                st.login()
            st.stop()
        if not st.user.get("iss") or not st.user.get("sub"):
            st.error("Sign-in did not supply a verified account identifier.")
            st.stop()
        cfg = private_config(cfg, st.user.get("iss"), st.user.get("sub"))
        if st.sidebar.button("Sign out"):
            st.session_state.clear()
            st.logout()
            st.stop()
    elif auth != "local":
        st.error("Unsupported authentication configuration.")
        st.stop()
    CHAT = cfg.storage_dir / "chat.json"
    try:
        init_session_state(cfg)
    except (OSError, ValueError, VectorStoreError, TimeoutError):
        st.error("Index unavailable. Check storage, model compatibility and the last backup.")
        st.stop()
    pipeline: RAGPipeline = st.session_state.pipeline

    # -------------------------------------------------------------------------
    # Sidebar: Document Upload, Indexing, Parameters & System Status
    # -------------------------------------------------------------------------
    with st.sidebar:
        developer = st.toggle("Developer diagnostics", value=False)
        st.header("📄 Knowledge Base")

        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more text-based PDFs to index locally.",
        )

        st.session_state.pdfs = {}
        if uploaded_files and (
            len(uploaded_files) > 20 or sum(u.size for u in uploaded_files) > 100 * 1024 * 1024
        ):
            st.error("Select at most 20 PDFs totaling at most 100 MiB.")
            st.stop()
        if uploaded_files:
            for upload in uploaded_files:
                raw = upload.getvalue()
                doc_id = compute_document_id(raw, Path(upload.name).name)
                st.session_state.pdfs[doc_id] = raw
            st.caption(f"Staged files ({len(uploaded_files)}):")
            for uf in uploaded_files:
                size_kb = len(uf.getvalue()) / 1024.0
                st.text(f"• {uf.name} ({size_kb:.1f} KB)")

        layout = st.checkbox("Read layout blocks and columns")
        tables = st.checkbox("Extract table rows")
        ocr = st.checkbox("OCR pages without text", help="Requires local Tesseract language data.")
        language = st.text_input("OCR languages", "eng") if ocr else ""
        process_clicked = st.button(
            "🚀 Process Documents",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
        )

        st.subheader("⚙️ Chunking & Retrieval")
        chunk_strategy = st.selectbox(
            "Chunking strategy",
            options=["tokens", "words"],
            index=0 if cfg.chunking_strategy == "tokens" else 1,
        )
        max_chunk = 254 if chunk_strategy == "tokens" else 1000
        chunk_size = st.slider(
            "Chunk size",
            min_value=50,
            max_value=max_chunk,
            value=min(cfg.chunk_size, max_chunk),
            step=10,
            help="all-MiniLM-L6-v2 supports up to 256 tokens (254 content tokens).",
        )
        chunk_overlap = st.slider(
            "Chunk overlap",
            min_value=0,
            max_value=max(0, chunk_size - 10),
            value=min(cfg.chunk_overlap, max(0, chunk_size - 10)),
            step=5,
        )
        top_k = st.slider(
            "Top-K retrieved chunks",
            min_value=1,
            max_value=15,
            value=cfg.top_k,
        )
        similarity_threshold = st.slider(
            "Similarity threshold",
            min_value=-0.20,
            max_value=0.90,
            value=float(cfg.similarity_threshold),
            step=0.05,
            help=(
                "Dense search cutoff. Hybrid search can also admit close keyword matches. "
                "Recommended: 0.10–0.30 for all-MiniLM-L6-v2 (values above 0.60 reject most valid matches)."
            ),
        )
        if similarity_threshold > 0.60:
            st.warning("Threshold > 0.60 is very strict and may filter out valid answers.")
        use_hybrid = st.checkbox(
            "Hybrid search (FAISS + BM25)",
            value=True,
            help="Combines semantic and expanded keyword searches using reciprocal rank fusion.",
        )

        rerank = st.checkbox(
            "Cross-encoder reranking",
            value=False,
            help="Compare each candidate with your question using a local MiniLM model. Adds latency.",
        )
        if rerank:
            from src.hybrid import load_reranker

            try:
                load_reranker()
            except (OSError, RuntimeError, ValueError, ImportError):
                st.warning("Reranker unavailable. Using normal search. See README for model setup.")
                rerank = False

        if process_clicked and uploaded_files:
            progress = st.progress(0, text="Starting PDF ingestion...")
            try:
                progress.progress(20, text="Extracting text and preprocessing PDFs...")
                stats = pipeline.index_pdfs(
                    sources=uploaded_files,
                    tables=tables,
                    layout=layout,
                    ocr_language=language.strip(),
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    strategy=chunk_strategy,
                    save_to_disk=True,
                    skip_duplicates=True,
                )
                progress.progress(100, text="Indexing complete!")
                st.session_state.last_ingestion_report = stats

                ing = stats["ingestion"]
                if ing["empty_pages"] or any(
                    f["metadata"].get("failed_pages") or f["metadata"].get("corrupt_pages")
                    for f in ing["files"]
                ):
                    st.warning(
                        f"Partial extraction. Read {ing['extracted_pages']} of {ing['total_pages']} pages. Review OCR and source quality."
                    )
                if ing["scanned_files_detected"] > 0:
                    st.warning(
                        f"{ing['scanned_files_detected']} file(s) appear to be scanned and may require OCR."
                    )
                if ing["failed_files"] > 0:
                    st.error(f"{ing['failed_files']} file(s) failed to load (encrypted or corrupted).")
                st.success(
                    f"Added {stats['chunks_added']} chunks "
                    f"(skipped {stats['duplicates_skipped']} duplicates) in {stats['indexing_time']}s."
                )
            except Exception:
                st.session_state.pop("pipeline", None)
                st.error("Indexing failed. Check file limits, OCR and storage. Refresh before retrying.")
                st.stop()

        # Clear Knowledge Base with confirmation
        if not st.session_state.confirm_clear_kb:
            if st.button("🗑️ Clear Knowledge Base", use_container_width=True):
                st.session_state.confirm_clear_kb = True
                st.rerun()
        else:
            st.warning("Clear all documents and saved chat?")
            col_c1, col_c2 = st.columns(2)
            with col_c1:
                if st.button("Confirm Clear", type="primary", use_container_width=True):
                    pipeline.clear_knowledge_base()
                    st.session_state.chat_history = []
                    save_chat(CHAT, [])
                    st.session_state.pdfs.clear()
                    st.session_state.last_ingestion_report = None
                    st.session_state.confirm_clear_kb = False
                    st.success("Knowledge base cleared.")
                    st.rerun()
            with col_c2:
                if st.button("Cancel", use_container_width=True):
                    st.session_state.confirm_clear_kb = False
                    st.rerun()

        st.divider()
        st.subheader("🤖 LLM Configuration")
        provider_options = ["gemini", "ollama", "openai"]
        default_provider_idx = (
            provider_options.index(cfg.llm_provider) if cfg.llm_provider in provider_options else 0
        )
        provider = st.selectbox(
            "LLM Provider",
            options=provider_options,
            index=default_provider_idx,
        )
        default_model = (
            cfg.gemini_model
            if provider == "gemini"
            else (cfg.ollama_model if provider == "ollama" else cfg.openai_model)
        )
        model_name = st.text_input(
            "Model Name",
            value=default_model,
            key=f"model_name_{provider}",
        )
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=float(cfg.temperature),
            step=0.05,
        )

        session_api_key: str | None = None
        if provider == "gemini":
            st.info(
                "Cloud mode: Retrieved document passages will be sent to Google Gemini API. "
                "Uses `GEMINI_API_KEY` from `.env` or the field below."
            )
            if not cfg.gemini_api_key:
                entered_key = st.text_input(
                    "Gemini API Key (free tier, session only)",
                    type="password",
                    key="gemini_session_api_key",
                    help="Get a free key at https://aistudio.google.com/apikey",
                )
                session_api_key = entered_key.strip() or None
        elif provider == "openai":
            st.info(
                "Cloud mode: Retrieved document passages will be sent to OpenAI API. "
                "Requires `OPENAI_API_KEY` in environment."
            )
            if not cfg.openai_api_key:
                entered_key = st.text_input(
                    "OpenAI API Key (session only)",
                    type="password",
                    key="openai_session_api_key",
                )
                session_api_key = entered_key.strip() or None

        pipeline.cloud_allowed = provider == "ollama" or st.checkbox(
            "Allow this provider to receive my question, selected passages and relevant chat history",
            key=f"allow_{provider}",
            value=False,
        )
        current_explicit_key = getattr(pipeline.generator, "_explicit_api_key", None)
        if (
            getattr(pipeline.generator, "provider_name", None) != provider
            or getattr(pipeline.generator, "model", None) != model_name
            or (provider in {"gemini", "openai"} and current_explicit_key != session_api_key)
        ):
            pipeline.set_generator(
                provider=provider,
                model=model_name,
                api_key=session_api_key,
            )

        st.divider()
        st.subheader("🩺 System Status")
        if provider != "ollama" and st.button("Check model availability"):
            ok, message = pipeline.generator.probe_model()
            (st.success if ok else st.warning)(message)
        health = st.session_state.get("health")
        if not health or health[0] is not pipeline.generator or time.monotonic() - health[1] > 30:
            health = (pipeline.generator, time.monotonic(), pipeline.generator.health_check())
            st.session_state.health = health
        llm_ok, llm_msg = health[2]
        if llm_ok:
            st.success(llm_msg)
        else:
            st.warning(llm_msg)

        store_stats = pipeline.vector_store.get_stats()
        docs = {c["document_id"]: c["source"] for c in pipeline.vector_store.chunks}
        if docs:
            selected = st.selectbox(
                "Indexed PDF", list(docs), format_func=lambda d: f"{docs[d]} ({d[-6:]})"
            )
            if st.checkbox("Remove selected PDF from search", key=f"remove-{selected}"):
                st.caption("Removal also deletes this workspace's saved conversation.")
                if st.button("Confirm removal"):
                    pipeline.vector_store.remove_document(selected)
                    st.session_state.chat_history = []
                    save_chat(CHAT, [])
                    st.session_state.pdfs.pop(selected, None)
                    st.session_state.last_ingestion_report = None
                    st.rerun()

        st.subheader("Conversation")
        persist = st.toggle(
            "Save chat on this computer",
            help="Stored as plaintext in this workspace, including passages.",
        )
        if CHAT.exists():
            if st.button("Restore saved chat"):
                try:
                    st.session_state.chat_history = valid_history(
                        json.loads(CHAT.read_text(encoding="utf8")), set(docs)
                    )
                except (OSError, ValueError, TypeError, AttributeError):
                    st.error("Saved chat could not be read.")
                    st.stop()
                st.rerun()
            if st.button("Delete saved chat"):
                save_chat(CHAT, [])
                st.rerun()
        if persist and st.button("Save current conversation"):
            save_chat(CHAT, st.session_state.chat_history)
            st.rerun()

    st.title("PDF workspace")
    st.caption("Ask across your library or open a citation to inspect the original page.")
    if auth == "local" and developer:
        evaluation_panel()

    # Statistics Dashboard
    store_stats = pipeline.vector_store.get_stats()
    last_lat = st.session_state.latencies[-1] if st.session_state.latencies else {}
    ing_summary = (
        st.session_state.last_ingestion_report.get("ingestion", {})
        if st.session_state.last_ingestion_report
        else {}
    )
    total_pages_display = ing_summary.get("total_pages", store_stats["unique_pages_indexed"])

    if developer:
        m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
        m1.metric("Documents", store_stats["unique_documents"])
        m2.metric("PDF Pages", total_pages_display)
        m3.metric("Chunks", store_stats["total_chunks"])
        m4.metric("Embeddings", store_stats["total_vectors"])
        m5.metric("Dimensions", store_stats["dimension"])
        m6.metric(
            "Retrieval",
            f"{last_lat.get('retrieval_time', 0.0):.3f}s" if last_lat else "—",
        )
        m7.metric(
            "Generation",
            f"{last_lat.get('generation_time', 0.0):.2f}s" if last_lat else "—",
        )

    col_hdr1, col_hdr2 = st.columns([5, 1])
    with col_hdr2:
        if st.button("🧹 Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            if persist:
                save_chat(CHAT, [])
            st.rerun()

    st.divider()

    # Render conversation history
    for turn, msg in enumerate(st.session_state.chat_history):
        with st.chat_message(msg["role"]):
            st.text(msg["content"].replace("**", ""))
            if msg["role"] == "assistant":
                if developer:
                    with st.expander("Request diagnostics"):
                        st.json({k: msg.get(k) for k in ("status", "route", "diagnostics", "timing")})
                        st.json(
                            [
                                {k: s.get(k) for k in ("source_id", "score", "chunk_id")}
                                for s in msg.get("sources", [])
                            ]
                        )
                if developer and msg.get("timing"):
                    t = msg["timing"]
                    st.caption(
                        f"Retrieval: {t['retrieval_time']:.3f}s | "
                        f"Generation: {t['generation_time']:.2f}s | "
                        f"Total: {t['total_time']:.2f}s"
                    )
                render_source_citations(turn, msg)

    # Chat input
    suggestion = None
    if not st.session_state.chat_history and docs:
        prompts = ["Summarize all documents.", "What are the key findings?"]
        if len(docs) > 1:
            prompts.append("Compare the documents.")
        for col, prompt in zip(st.columns(len(prompts)), prompts):
            if col.button(prompt, use_container_width=True):
                suggestion = prompt
    user_question = suggestion or st.chat_input(
        "Ask a question about your uploaded PDFs...", max_chars=4000
    )
    if user_question:
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.text(user_question)

        history_for_prompt = [
            {k: m[k] for k in ("role", "content", "route", "identifiers") if k in m}
            for m in st.session_state.chat_history[:-1]
        ]

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating grounded answer..."):
                token_stream, result_holder = pipeline.stream_ask(
                    question=user_question,
                    top_k=top_k,
                    similarity_threshold=similarity_threshold,
                    conversation_history=history_for_prompt,
                    temperature=temperature,
                    use_hybrid=use_hybrid,
                    rerank=rerank,
                )
                provisional = st.empty()
                answer_text = ""
                for token in token_stream:
                    answer_text += token
                    provisional.text("Draft pending citation checks\n" + answer_text)
                provisional.empty()
                answer_text = result_holder.get("answer", answer_text)

            timing = {
                "retrieval_time": result_holder.get("retrieval_time", 0.0),
                "generation_time": result_holder.get("generation_time", 0.0),
                "total_time": result_holder.get("total_time", 0.0),
            }
            st.session_state.latencies.append(timing)
            st.caption(
                f"Retrieval: {timing['retrieval_time']:.3f}s | "
                f"Generation: {timing['generation_time']:.2f}s | "
                f"Total: {timing['total_time']:.2f}s"
            )

            assistant_record = {
                "role": "assistant",
                "content": repair_unicode(str(answer_text)),
                **{k: result_holder.get(k) for k in ("route", "identifiers", "diagnostics", "status")},
                "sources": result_holder.get("sources", []),
                "cited_source_ids": result_holder.get("cited_source_ids", []),
                "question_type": result_holder.get("question_type"),
                "coverage_note": result_holder.get("coverage_note"),
                "evidence_warnings": result_holder.get("evidence_warnings", []),
                "invalid_citations": result_holder.get("invalid_citations", []),
                "timing": timing,
            }
            if revision(cfg.chunks_metadata_path) != pipeline.vector_store.revision:
                st.rerun()
            st.session_state.chat_history.append(assistant_record)
            if persist:
                save_chat(CHAT, st.session_state.chat_history)
            st.rerun()


if __name__ == "__main__":
    main()
