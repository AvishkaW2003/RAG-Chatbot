# System Architecture

This project implements a modular, from-scratch **Retrieval-Augmented Generation (RAG)** system divided into two independent pipelines:

1. **Document Indexing Pipeline (Offline / Ingestion):** Converts raw PDFs into searchable semantic vectors persisted on disk.
2. **Question Answering Pipeline (Online / Inference):** Converts a user's question into a query vector, retrieves the most relevant passages, augments a grounded prompt, and generates a cited answer.

## Architecture Diagram

```mermaid
flowchart LR
    subgraph A["A. Document Indexing Pipeline"]
        direction LR
        A1["PDF Upload<br/>(Single / Multiple)"] --> A2["Text Extraction<br/>(PyPDF page-by-page)"]
        A2 --> A3["Text Cleaning<br/>(Whitespace & line breaks)"]
        A3 --> A4["Text Chunking<br/>(200 tokens, 40 overlap)"]
        A4 --> A5["Embedding Generation<br/>(all-MiniLM-L6-v2, 384-d)"]
        A5 --> A6["FAISS Index<br/>(IndexFlatIP, L2-norm)"]
        A6 --> A7["Persistent Storage<br/>(vector_index.faiss + chunks.json)"]
    end

    subgraph B["B. Question Answering Pipeline"]
        direction LR
        B1["User Question"] --> B2["Query Embedding<br/>(all-MiniLM-L6-v2, 384-d)"]
        B2 --> B3["Similarity Search<br/>(FAISS IndexFlatIP)"]
        A7 -. "Reloads Index & Metadata" .-> B3
        B3 --> B4["Top-K Retrieval<br/>(K=5, threshold filter)"]
        B4 --> B5["Context Construction<br/>(Source IDs S1..Sk + budget)"]
        B5 --> B6["Prompt Augmentation<br/>(Grounding + Untrusted Data tags)"]
        B6 --> B7["LLM Generation<br/>(Ollama llama3.2:3b / OpenAI)"]
        B7 --> B8["Answer with Source Citations<br/>(Validated IDs + Latency)"]
    end
```

## Architectural Principles

- **Separation of Concerns:** Ingestion (`document_loader.py`, `preprocessing.py`, `chunker.py`), representation (`embeddings.py`), indexing (`vector_store.py`), retrieval (`retriever.py`), prompting (`prompt_builder.py`), generation (`generator.py`), and orchestration (`rag_pipeline.py`) each live in focused, independently testable modules.
- **Deterministic Deduplication:** Every PDF receives a SHA-256 content-derived `document_id` so re-uploading the same PDF skips duplicate indexing rather than polluting search results with identical chunks.
- **Strict Index-Metadata Alignment:** Vector `i` in `storage/vector_index.faiss` corresponds 1-to-1 with entry `i` in `storage/chunks.json`. Both are validated on every mutation and reload.
- **Local-First Privacy:** By default, PDF extraction, embedding generation (`all-MiniLM-L6-v2`), FAISS search, and LLM inference (`Ollama llama3.2:3b`) run entirely on localhost. Selecting OpenAI explicitly warns the user that retrieved passages leave the local machine.
- **Defense Against Hallucinations & Prompt Injection:**
  - If the index is empty or no chunks pass the similarity threshold, the pipeline abstains immediately without calling the LLM.
  - Retrieved passages are wrapped in `<retrieved_documents>` delimiters and explicitly marked as untrusted data.
  - Post-generation citation validation distinguishes actually retrieved sources from source identifiers cited in the model's answer, flagging any fabricated citation IDs.
