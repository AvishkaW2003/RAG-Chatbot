# Implementation Guide

This document maps every module, class, and function in the codebase to its role in the RAG architecture.

---

## Project Structure Notes

The project follows the requested modular layout rooted at the workspace directory (`c:\Users\USER\Desktop\RAG` / `pdf-rag-chatbot/`):
- `storage/vector_index.faiss` and `storage/chunks.json` are generated at runtime when documents are indexed (rather than committing invalid empty binary files).
- `evaluation/results.json` is generated at runtime when `RAGEvaluator.evaluate(..., output_path="evaluation/results.json")` runs.
- `evaluation/test_questions.json` provides a starter schema with answerable and unanswerable sample questions.

---

## Module-by-Module Breakdown

### 1. `config.py`
- **`AppConfig`:** Immutable dataclass loading paths, model names, chunking parameters, retrieval parameters, and LLM settings from environment variables via `python-dotenv`.
- **`AppConfig.openai_api_key`:** Property reading `OPENAI_API_KEY` dynamically from the environment so secrets are never stored in logs or object representations.
- **`configure_logging()` / `get_config()`:** Initializes structured logging and ensures runtime directories (`data/raw`, `data/processed`, `storage`, `evaluation`) exist.

### 2. `src/document_loader.py`
- **`compute_document_id(raw_bytes, source_name)`:** Produces a deterministic SHA-256 content-derived ID for deduplication.
- **`load_pdf_from_bytes(...)` & `load_pdf_file(...)`:** Extracts text page-by-page using `pypdf.PdfReader`, preserves PDF metadata (`/Title`, `/Author`, etc.), handles empty/corrupted/encrypted PDFs gracefully, and detects likely scanned PDFs (`likely_scanned=True` when pages contain images with little or no extractable text).
- **`load_pdfs(sources, password=None)`:** Accepts single or multiple file paths or binary file-like objects (such as Streamlit `UploadedFile`), returning an **`IngestionReport`** containing `records` and per-file `DocumentIngestionStatus` diagnostics.

### 3. `src/preprocessing.py`
- **`clean_text(text)`:** Normalizes Unicode (`NFKC`), strips invisible zero-width/soft-hyphen characters, unifies line breaks, rejoins hyphenated line-end words, collapses excessive horizontal spaces, and preserves paragraph breaks, punctuation, casing, and technical terms.
- **`preprocess_documents(records)`:** Applies `clean_text` across extracted page records and drops blank pages without mutating inputs.

### 4. `src/chunker.py`
- **`ChunkConfig`:** Validates `chunk_size`, `chunk_overlap`, and clamps token-based chunk sizes to `max_model_tokens - 2` (254 content tokens for `all-MiniLM-L6-v2`).
- **`TokenizerAdapter` & `get_tokenizer()`:** Wraps HuggingFace `AutoTokenizer` for exact WordPiece tokenization with a cached, deterministic regex fallback when running offline.
- **`chunk_by_words(...)` & `chunk_by_tokens(...)`:** Sliding-window chunkers supporting configurable overlap.
- **`chunk_documents(...)`:** Produces chunk dicts carrying `chunk_id`, `document_id`, `source`, `page`, `text`, `chunk_position`, `word_count`, and `token_count`.

### 5. `src/embeddings.py`
- **`l2_normalize(vectors)`:** Safe float32 L2 normalization along the last axis.
- **`load_embedding_model(model_name)`:** `@lru_cache`-backed loader for `SentenceTransformer` (`sentence-transformers/all-MiniLM-L6-v2`).
- **`EmbeddingGenerator`:**
  - `embed_texts(texts, batch_size)` -> returns `(N, 384)` float32 normalized vectors.
  - `embed_chunks(chunks)` -> embeds chunk texts in batches.
  - `embed_query(query)` -> embeds a single user question into `(1, 384)` float32 vector.

### 6. `src/vector_store.py`
- **`FaissVectorStore`:** Wraps `faiss.IndexFlatIP` alongside aligned `chunks` metadata.
  - `add_chunks(chunks, embeddings, skip_duplicates=True)` -> validates 2D shape & dimension, prevents duplicate `document_id`/`chunk_id` ingestion, and verifies `index.ntotal == len(chunks)`.
  - `search(query_embedding, top_k)` -> exact inner-product search sorted descending by score.
  - `save()` / `load()` -> persists and reloads `vector_index.faiss` and `chunks.json` with strict dimension and count validation.
  - `rebuild()` / `clear()` / `get_stats()` -> index lifecycle and inspection helpers.

### 7. `src/retriever.py`
- **`SemanticRetriever` & `RetrievalResult`:** Embeds a natural-language query, searches `FaissVectorStore`, handles empty indexes and `top_k > index_size`, filters results below `similarity_threshold`, sorts descending, and records `retrieval_time`.

### 8. `src/prompt_builder.py`
- **`SYSTEM_GROUNDING_INSTRUCTIONS`:** Enforces document-only answering, treats retrieved passages as untrusted data, prohibits invented facts/citations, and instructs abstention on insufficient context.
- **`build_rag_prompt(...)`:** Formats bounded conversation history, assigns source identifiers (`[S1]`, `[S2]`, ...), stays within `context_window_tokens - reserved_output_tokens`, and returns a **`BuiltPrompt`**.
- **`extract_cited_source_ids(answer_text, valid_source_ids)`:** Separates valid cited IDs from any hallucinated citation IDs.

### 9. `src/generator.py`
- **`BaseLLMGenerator`:** Abstract provider interface with `generate()`, `stream()`, and `health_check()`.
- **`OllamaGenerator`:** Calls `http://localhost:11434/api/chat` (and `/api/tags` for health checks) with configurable model (`llama3.2:3b`), temperature, `top_p`, `num_predict`, timeout, local proxy bypass, and streaming support.
- **`GeminiGenerator`:** Calls Google Gemini's REST API (`gemini-3.5-flash-lite` default) using `GEMINI_API_KEY` in the `x-goog-api-key` header with `system_instruction`, `contents`, and SSE streaming support.
- **`OpenAIGenerator`:** Optional cloud generator reading `OPENAI_API_KEY` from environment variables.
- **`create_generator(...)`:** Factory returning the configured provider.

### 10. `src/rag_pipeline.py`
- **`RAGPipeline`:** Connects all components:
  - `index_pdfs(...)` runs loading -> cleaning -> chunking -> embedding -> FAISS storage -> persistence.
  - `ask(...)` and `stream_ask(...)` run retrieval -> relevance check -> prompt building -> generation -> citation validation, returning structured output with `sources`, `cited_sources`, `invalid_citations`, `retrieval_time`, `generation_time`, and `total_time`.

### 11. `src/evaluator.py`
- **`precision_at_k`**, **`recall_at_k`**, **`hit_rate_at_k`**, **`reciprocal_rank`**, **`token_f1`**, **`faithfulness_lexical_score`**, **`is_abstention`**.
- **`RAGEvaluator`:** Runs retrieval-only or end-to-end evaluation over `evaluation/test_questions.json` and writes real measured outputs to `evaluation/results.json`.

### 12. `app.py`
- Streamlit web application providing multi-PDF upload, indexing progress bar, knowledge-base management with clear confirmation, chunk/retrieval/LLM sidebar controls, streaming chat UI, expandable cited/retrieved passages, and live latency/index metrics.
