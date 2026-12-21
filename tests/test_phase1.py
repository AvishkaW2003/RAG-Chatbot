from unittest.mock import Mock
import numpy as np
from src.chunker import chunk_documents
from src.hybrid import fuse, rewrite
from src.retriever import SemanticRetriever
from src.vector_store import FaissVectorStore


def test_section_boundaries():
    page = {"document_id": "d", "source": "file.pdf", "page": 2,
            "text": "4. Emergency Information\nContact a vet.\n5. Weight & Growth Tracking\nRecord weight."}
    chunks = chunk_documents([page], strategy="words")
    assert len(chunks) == 2
    assert chunks[1]["text"].split() == "5. Weight & Growth Tracking Record weight.".split()
    assert chunks[1]["chunk_id"] == "d_p2_c1"


def test_expansion_and_fusion():
    assert rewrite("Can I monitor my weight?") == "monitor weight tracking"
    scores = fuse([["a", "b"], ["b", "c"]])
    assert scores["b"] == 1 / 62 + 1 / 61
    assert scores["a"] > scores["c"]


def test_sparse_recovery_and_refresh():
    store = FaissVectorStore(2)
    chunks = [dict(chunk_id=str(i), document_id="d", source="a", page=1, text="Unrelated")
              for i in range(20)]
    store.add_chunks(chunks, np.array([[1, 0]] * 20, dtype="float32"))
    embedder = Mock()
    embedder.embed_query.return_value = np.array([[1, 0]], dtype="float32")
    retriever = SemanticRetriever(embedder, store)
    query = "ZX42 inspection"
    retriever.retrieve(query, top_k=1)
    target = dict(chunks[0], chunk_id="target", document_id="other", text=query)
    store.add_chunks([target], np.array([[0, 1]], dtype="float32"))
    assert retriever.retrieve(query, top_k=1, use_hybrid=False).results[0]["text"] != query
    result = retriever.retrieve(query, top_k=2)
    assert any(h["text"] == query and h["score"] == 0 for h in result.results)
    store.rebuild(chunks + [dict(target, text="Other")], np.array([[1, 0]] * 21, dtype="float32"))
    assert all("bm25_score" not in h for h in retriever.retrieve(query).results)


def test_rerank_before_truncation():
    store = FaissVectorStore(2)
    store.add_chunks([dict(chunk_id=t, document_id="d", source="a", page=1, text=t)
                      for t in ["first", "second"]], np.array([[1, 0], [.8, .6]], dtype="float32"))
    model, embedder = Mock(), Mock()
    model.predict.return_value = [.1, .9]
    embedder.embed_query.return_value = np.array([[1, 0]], dtype="float32")
    r = SemanticRetriever(embedder, store, reranker=model)
    assert r.retrieve("query", top_k=1, rerank=True).results[0]["text"] == "second"


def test_ordinal_and_typo_recovery():
    from src.hybrid import BM25, canonical_query, rewrite

    chunks = [
        {"chunk_id": f"pad{i}", "document_id": "d", "source": "a", "page": 1, "text": "Law general overview text."}
        for i in range(10)
    ]
    chunks.append({"chunk_id": "target1", "document_id": "d", "source": "a", "page": 2, "text": "Law 1: Never outshine the master."})
    bm25 = BM25(chunks)
    assert canonical_query("what ia the first low", postings=bm25.postings) == "1 law"
    assert "1" in rewrite("what is the first law", postings=bm25.postings).split()
    top_ids = [chunks[i]["chunk_id"] for i, _ in bm25.search("1 law", 3)]
    assert top_ids[0] == "target1"
