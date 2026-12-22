# PDF Question Answering Chatbot Using RAG (From Scratch)

**Private evaluation build. Public deployment is blocked.** See [measured results and limitations](docs/results.md), [audit](docs/audit.md), [architecture in English and Sinhala](docs/architecture.md) and [deployment, authentication and recovery](docs/operations.md).

From Git Bash with the existing environment, run
~~~bash
./.venv/Scripts/python.exe -m streamlit run app.py
~~~
Open http://127.0.0.1:8501. Save a full backup of storage and retain original PDFs before changing the index. New saves use schema 2 and require the new reader. A separate volume is required to rebuild for a new model. The Docker image defaults to authenticated mode. Local mode is for one trusted user only.

Counting, numbered lookups and enumeration use indexed structure when available. Ask for a filename to narrow the scope. Counts distinguish stated totals from observed entries. A partial result identifies gaps. Check paired citations for ambiguous scan text. Generated answers require a configured model and explicit permission for cloud processing. Developer diagnostics shows routing, retrieval scores and timing. Responses are provisional while streaming.



A complete, modular, educational **Retrieval-Augmented Generation (RAG)** application built from scratch in Python — without LangChain or LlamaIndex — so you can inspect and understand every stage of document ingestion, chunking, semantic embedding, FAISS vector search, prompt grounding, local LLM generation, and evaluation.

---

## Features

- **Multi-PDF Ingestion:** Upload one or multiple PDFs via Streamlit or load from disk with PyPDF, including metadata extraction, corrupt/encrypted error handling, and scanned-PDF detection.
- **Semantic-Preserving Preprocessing:** Cleans PDF whitespace and line-break artifacts without stripping stopwords or stemming words needed by Transformer encoders.
- **Configurable Chunking:** Supports token-based chunking (default: `200` tokens, `40` overlap, aligned with `all-MiniLM-L6-v2`'s 256-token limit) and word-based chunking.
- **Dense Semantic Embeddings:** Uses `sentence-transformers/all-MiniLM-L6-v2` to generate L2-normalized 384-dimensional vectors with batching and model caching.
- **Persistent Vector Search:** Uses `faiss.IndexFlatIP` for exact cosine similarity search, paired with synchronized `chunks.json` metadata and duplicate document prevention.
- **Grounded Prompting & Citation Validation:** Mitigates hallucinations and prompt injection by wrapping retrieved chunks as untrusted data with explicit `[S1]`, `[S2]` source IDs and validating cited IDs in the final answer.
- **Local-First LLM Support:** Uses **Ollama (`llama3.2:3b`)** locally by default (no paid API key required), with **OpenAI API** available as an optional cloud provider.
- **Interactive Streamlit UI:** Multi-file upload, sidebar tuning controls, streaming answers, expandable passages with page numbers & similarity scores, conversation history, and optional developer diagnostics.
- **Evaluation & Learning Notebook:** Includes retrieval/generation metrics (`src/evaluator.py`) and a 17-section step-by-step Jupyter Notebook (`notebooks/RAG_From_Scratch.ipynb`).

---

## Retrieval settings

Hybrid search runs FAISS on the original question and BM25 over all indexed
chunks on a keyword rewrite with limited English verb expansions. Reciprocal
rank fusion combines the lists. Scores shown as similarity remain cosine scores.
Hybrid mode admits local matches containing at least two distinct topic words
when all topic words occur together within a two-word gap budget. At cutoffs
up to 0.20 this can bypass the cosine cutoff for BM25 hits. Higher cutoffs
allow a 0.02 margin. Disable hybrid mode for dense-only filtering.

New ingestion splits each page at short numbered, uppercase and Markdown
heading lines before applying the existing sliding windows. Numbered lists
can also split. Previously indexed PDFs retain their old boundaries. Rebuild
from the original PDFs to change them. Keep copies of all PDFs before clearing
an index. The keyword index refreshes automatically after ingestion or rebuild.

The optional cross-encoder compares the question with up to 20 candidates
(or Top-K if larger) before final selection. The app uses cached weights.
To populate the cache on another machine, run this in the project environment.

```powershell
python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
```

With the Pet Health Passport index loaded, run the read-only retrieval checks.

```powershell
python -m evaluation.pet_retrieval
python -m evaluation.pet_retrieval --rerank
```

These checks measure passage ranking and count unsupported questions with
retrieved passages. They do not measure generated answer correctness.

## System Architecture

```mermaid
flowchart LR
    subgraph A["A. Document Indexing Pipeline"]
        direction LR
        A1["PDF Upload"] --> A2["Text Extraction (PyPDF)"]
        A2 --> A3["Text Cleaning"]
        A3 --> A4["Token Chunking (200 / 40)"]
        A4 --> A5["Embeddings (all-MiniLM-L6-v2)"]
        A5 --> A6["FAISS IndexFlatIP"]
        A6 --> A7["Persistent Storage"]
    end

    subgraph B["B. Question Answering Pipeline"]
        direction LR
        B1["User Question"] --> B2["Query Embedding"]
        B2 --> B3["Similarity Search"]
        A7 -. "Reloads Index" .-> B3
        B3 --> B4["Top-K Retrieval (K=5)"]
        B4 --> B5["Context Construction"]
        B5 --> B6["Prompt Augmentation"]
        B6 --> B7["LLM (Ollama / OpenAI)"]
        B7 --> B8["Grounded Answer + Citations"]
    end
```

See [docs/architecture.md](docs/architecture.md), [docs/rag_theory.md](docs/rag_theory.md), and [docs/implementation_guide.md](docs/implementation_guide.md) for deep dives.

---

## Technology Stack & Library Roles

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| Language | Python 3.11+ (tested on 3.13.1) | Core runtime |
| PDF Extraction | `pypdf` | Extracts text page-by-page and reads PDF metadata |
| Embeddings | `sentence-transformers`, `transformers`, `torch` | Runs `all-MiniLM-L6-v2` to produce 384-d semantic vectors |
| Vector Search | `faiss-cpu` | Exact inner-product (`IndexFlatIP`) similarity search and disk persistence |
| Numerics | `numpy` | Float32 vector math and L2 normalization |
| Local LLM | Ollama (`llama3.2:3b`) via `requests` | Local autoregressive answer generation with streaming |
| Optional Cloud LLM | `openai` | Optional GPT API generation when `OPENAI_API_KEY` is provided |
| Frontend | `streamlit` | Interactive web chatbot, sidebar settings, and dashboard |
| Config | `python-dotenv` | Loads `.env` settings safely without hardcoding secrets |
| Notebook & Viz | `jupyter`, `scikit-learn`, `matplotlib` | Interactive `RAG_From_Scratch.ipynb` and PCA vector visualization |
| Testing | `pytest` | Automated unit and mocked integration tests |

---

## Project Structure

```text
pdf-rag-chatbot/
├── app.py                        # Streamlit web application
├── config.py                     # Environment & path configuration
├── requirements.txt              # Python dependencies
├── README.md
├── .env.example                  # Sample environment variables
├── .gitignore
├── data/
│   ├── raw/                      # Optional raw PDF storage
│   └── processed/                # Optional processed outputs
├── storage/                      # Runtime FAISS index & chunks.json
├── src/
│   ├── __init__.py
│   ├── document_loader.py        # PyPDF extraction, stats & scanned PDF detection
│   ├── preprocessing.py          # Non-destructive text cleaning
│   ├── chunker.py                # Token-based & word-based overlapping chunker
│   ├── embeddings.py             # all-MiniLM-L6-v2 embeddings & L2 normalization
│   ├── vector_store.py           # FAISS IndexFlatIP + JSON metadata sync
│   ├── retriever.py              # Semantic Top-K search & threshold filtering
│   ├── prompt_builder.py         # Grounding, prompt-injection defense & citations
│   ├── generator.py              # Ollama (default) & OpenAI (optional) clients
│   ├── rag_pipeline.py           # End-to-end indexing & QA orchestration
│   └── evaluator.py              # Precision@K, Recall@K, Hit Rate, MRR & QA checks
├── notebooks/
│   └── RAG_From_Scratch.ipynb    # 17-section interactive RAG tutorial
├── evaluation/
│   └── test_questions.json       # Sample evaluation dataset (results.json generated at runtime)
├── tests/
│   ├── test_chunker.py
│   ├── test_embeddings.py
│   ├── test_retriever.py
│   └── test_pipeline.py
└── docs/
    ├── architecture.md
    ├── rag_theory.md
    └── implementation_guide.md
```

---

## Setup Instructions (Windows PowerShell)

### 1. Create and Activate a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(Note: If you already have `torch` installed globally and want to reuse system packages, you may use `python -m venv .venv --system-site-packages`.)*

### 2. Install Python Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure Environment Variables

```powershell
Copy-Item .env.example .env
```

Choose your LLM provider in `.env`:

- **Option A — Google Gemini Free API Key (Recommended if not running Ollama locally):**
  1. Get a free API key from **https://aistudio.google.com/apikey**.
  2. In `.env`, set:
     ```dotenv
     LLM_PROVIDER=gemini
     GEMINI_API_KEY=your_key_here
     GEMINI_MODEL=gemini-3.5-flash-lite
     ```
  *(Alternatively, select `gemini` in the Streamlit sidebar and paste your key into the session-only field.)*
- **Option B — Local Ollama (100% offline):** Set `LLM_PROVIDER=ollama` and follow Step 4 below.
- **Option C — OpenAI API:** Set `LLM_PROVIDER=openai` and provide `OPENAI_API_KEY`.

### 4. Install Ollama & Download `llama3.2:3b`

1. Download and install Ollama for Windows from [https://ollama.com/download](https://ollama.com/download).
2. Verify Ollama is installed and running:
   ```powershell
   ollama --version
   ```
3. Download the default local LLM:
   ```powershell
   ollama pull llama3.2:3b
   ```
4. Verify the model is listed and the local server (`http://localhost:11434`) responds:
   ```powershell
   ollama list
   Invoke-RestMethod -Uri http://localhost:11434/api/tags
   ```

---

## Running the Application

### Start the Streamlit Chatbot

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

1. Upload one or more PDF files in the left sidebar.
2. Click **Process Documents** to extract, chunk, embed, and save to `storage/`.
3. Ask natural-language questions in the chat box and inspect cited `[S1]` passages, page numbers, similarity scores, and latency metrics.

### Run the Educational Jupyter Notebook

```powershell
.\.venv\Scripts\python.exe -m jupyter notebook notebooks/RAG_From_Scratch.ipynb
```

### Run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### Run Programmatic Usage / Evaluation Example

```python
from src.rag_pipeline import RAGPipeline
from src.evaluator import RAGEvaluator

pipeline = RAGPipeline()
pipeline.index_pdfs(["path/to/your_document.pdf"])
response = pipeline.ask("What are the key takeaways?")
print(response["answer"])
print(response["cited_sources"])

evaluator = RAGEvaluator(pipeline)
dataset = evaluator.load_dataset("evaluation/test_questions.json")
report = evaluator.evaluate(dataset, top_k=5, output_path="evaluation/results.json")
print(report["retrieval_metrics"])
```

---

## Troubleshooting

- **`Cannot connect to Ollama at http://localhost:11434`**: Ensure the Ollama desktop app or `ollama serve` is running, and run `ollama pull llama3.2:3b`.
- **First run downloads HuggingFace model**: `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) is downloaded once and cached locally by `sentence-transformers`. Ensure internet access on first run.
- **Scanned PDF returns 0 chunks**: PyPDF extracts embedded text only. If `likely_scanned=True` warning appears, run OCR (e.g., Tesseract / OCRmyPDF) on the PDF first.
- **Insufficient-context response on valid PDF**: Try lowering the **Similarity threshold** slider in the sidebar (e.g., from `0.20` to `0.10`) or increasing **Top-K**.

---

## Known Limitations

- Scanned image-only PDFs are detected and flagged, not OCR-processed out of the box.
- Complex multi-column layouts or dense tables in PDFs may extract in reading-stream order depending on PDF encoding.
- Generation faithfulness metrics in `evaluator.py` use lightweight lexical/embedding heuristics unless paired with an LLM-as-a-judge framework.

---

## Future Enhancements

- **Semantic Chunking:** Split text at topic shifts rather than fixed token counts.
- **Query Rewriting:** Expand follow-up questions into standalone search queries using conversation history.
- **Multilingual Embeddings & Local Language Support:** Swap `all-MiniLM-L6-v2` for multilingual models (e.g., `paraphrase-multilingual-MiniLM-L12-v2` or BGE-M3) to support Sinhala and Tamil PDFs.
- **OCR Integration:** Add `pytesseract` / `pdf2image` fallback for scanned PDFs.
- **Production Stack:** Separate FastAPI backend + React frontend + Docker containerization.
- **Advanced Evaluation & Architectures:** Integrate RAGAS, Agentic RAG (tool-calling retrieval loops), and GraphRAG (entity-relationship knowledge graphs).

## Phase 2 question answering

The same routing applies to chat and streaming. Try these questions with your own filenames.

- "Summarize alpha.pdf" uses all passages that fit. Long inputs use representative excerpts and show a coverage notice.
- "Compare alpha.pdf and beta.pdf" interleaves sources so the model sees both files.
- "What is on page 2 of alpha.pdf?" restricts evidence to the indexed page.
- "List all features" requests a cited list. Follow with "Explain the second one" to search using the previous list item.

Use exact filenames to limit retrieval. Without a filename, broad requests can include all indexed PDFs.
These requests bypass the normal Top-K cutoff and can send more text to your configured LLM provider.
Conversation history comes from the active chat session. English patterns identify question types and list references.

After generation, the app checks for uncited claims, missing numbers or acronyms, weak word overlap
and missing comparison citations. These local checks can miss contradictions or flag paraphrases.
Review the linked passages before relying on a claim. Streaming displays text before checks finish.

## PDF workspace

Run `python -m streamlit run app.py` after installing requirements.
Local mode is single-user. OIDC mode partitions storage by verified identity. Reload after a conflicting edit.

- Click a citation below an answer to see its passage and page. Keep the PDF
  attached or reattach the same original under the same name. Highlights
  require matching text in the original PDF. OCR-only pages may lack them.
- Enable Save chat to replace storage/chat.json in plaintext after each
  answer. Restore saved chat loads it manually. Delete saved chat removes it.
  Clearing chat with saving enabled also deletes that file. Removing a PDF clears the current workspace chat and its saved copy. Reports and backups are separate.
- To change extraction settings, remove the selected PDF and reindex it.
  Table extraction appends detected grid rows and may repeat native text.
  OCR runs on pages without text. Install Tesseract language data and set
  TESSDATA_PREFIX to its tessdata directory. Use codes like eng or eng+fra.
- The prompt requests replies in the question language. For multilingual
  semantic search set EMBEDDING_MODEL_NAME to
  sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 and build a
  fresh index from originals. Back up storage before switching models.
  Never mix model vectors even if dimensions match. Expansion, routing,
  fallbacks and verification remain English-oriented.
- Generator health checks are cached for 30 seconds per session.

### Evaluation

Run `python -m evaluation.dashboard evaluation/test_questions.json` with a
dataset matching the indexed PDFs. In local mode, enable Developer diagnostics and open Evaluation results.
This replaces evaluation/results.json. Generation metrics are also displayed
when present in a RAGEvaluator report.

The local Pet Health Passport check ranked the target first on 8/8 questions.
One of three unsupported questions (GPS tracking) returned a passage.
This measures retrieval only on a small fixture.
