from unittest.mock import Mock
import numpy as np
import pytest

from config import get_config
from evaluation.corpus import manual, records
from src.chunker import chunk_documents
from src.document_loader import load_pdf_from_bytes
from src.generator import LLMError
from src.preprocessing import preprocess_documents
from src.privacy import private_config, valid_history
from src.rag_pipeline import RAGPipeline
from src.vector_store import FaissVectorStore, VectorStoreError
from src import snapshot


def pipeline(chunks):
    store = FaissVectorStore(2)
    store.add_chunks(chunks, np.tile(np.array([[1, 0]], dtype="float32"), (len(chunks), 1)))
    model = Mock()
    model.embed_query.return_value = np.array([[1, 0]], dtype="float32")
    return RAGPipeline(vector_store=store, embedder=model, generator=Mock())


def fixture(missing=()):
    pages, status = load_pdf_from_bytes(manual(missing), "manual.pdf")
    assert status.extracted_pages == 54 - len(missing)
    return pipeline(
        chunk_documents(preprocess_documents(pages), strategy="words", chunk_size=40, chunk_overlap=8)
    )


@pytest.mark.parametrize("missing", [(), (5, 12, 47)])
def test_scope_and_coverage(missing):
    p = fixture(missing)
    expected = [str(i) for i in range(1, 49) if i not in missing]
    for q in ("how many lows in this documnt", "How many laws are in this document?"):
        a = p.ask(q, top_k=1)
        assert f"{len(expected)} distinct" in a["answer"]
        assert "48 laws" in a["answer"]
    for q in ("list down the 48 lows", "List all 48 laws."):
        stream, a = p.stream_ask(q, top_k=1)
        assert "".join(stream) == a["answer"]
        assert a["identifiers"] == expected
        assert not a["invalid_citations"] and not a["evidence_warnings"]
        assert all(s["page"] <= 49 for s in a["sources"])
        if missing:
            assert a["status"] == "partial" and "5, 12, 47" in a["answer"]
    p.generator.generate.assert_not_called()
    p.embedder.embed_query.assert_not_called()


def test_followup():
    p = fixture()
    a = p.ask("List the first 3 laws")
    history = [dict(a, role="assistant", content=a["answer"])]
    assert p.ask("List the remaining entries", conversation_history=history)["identifiers"] == list(
        map(str, range(4, 49))
    )
    assert p.ask("explane the thrd one", conversation_history=history)["identifiers"] == ["3"]


def test_table_bullets_and_scoping():
    p = pipeline(
        records(
            [
                "Features\n- File export\n- Search\nFunctional Requirements\n1. Upload\n2. Print",
                "Employee ID | Name\n11 | A\n12 | B\n11 | A",
                "Chapter 5: Getting Started\nWelcome to this guide.",
            ],
            "alpha.pdf",
        )
        + records(["Chapter 5: Other"], "beta.pdf")
    )
    assert len(p.ask("show al features")["identifiers"]) == 2
    assert "2 distinct" in p.ask("How many functional requirements exist?")["answer"]
    assert "2 distinct" in p.ask("How many employees are listed?")["answer"]
    assert "Which PDF" in p.ask("how many chaptrs")["answer"]
    a = p.ask("show chapter 5 of alpha.pdf")
    assert {s["source"] for s in a["sources"]} == {"alpha.pdf"}


def test_provider_failure():
    p = pipeline(records(["Some evidence."]))
    p.generator.stream.side_effect = LLMError("sensitive provider details")
    stream, a = p.stream_ask("What is on page 1?")
    assert "sensitive" not in "".join(stream)
    assert a["status"] == "provider_error"
    p.generator.stream.side_effect = None
    p.generator.stream.return_value = iter([])
    stream, a = p.stream_ask("What is on page 1?")
    assert "model" in "".join(stream)
    p.generator.provider_name = "gemini"
    p.cloud_allowed = False
    assert p.ask("What is on page 1?")["status"] == "consent_required"


def test_storage_isolation(tmp_path):
    from dataclasses import replace

    cfg = replace(get_config(), storage_dir=tmp_path)
    a, b = [private_config(cfg, "issuer", x) for x in ("A", "B")]
    assert a.storage_dir != b.storage_dir
    with pytest.raises(PermissionError):
        private_config(cfg, "issuer", "")
    assert not valid_history(
        [dict(role="assistant", content="secret", sources=[dict(document_id="a")])], {"b"}
    )
    p = FaissVectorStore(2, a.vector_index_path, a.chunks_metadata_path)
    p.add_chunks(records(["Chapter 1: Private"]), np.eye(2, dtype="float32")[:1])
    p.save()
    assert not b.vector_index_path.exists()
    assert not RAGPipeline(config=b, embedder=Mock(), generator=Mock()).vector_store.document_ids


def test_snapshot(tmp_path, monkeypatch):
    paths = tmp_path / "i.faiss", tmp_path / "meta.json"
    p = pipeline(records(["Chapter 1: Start"])).vector_store
    p.save(*paths)
    stale = FaissVectorStore.load(*paths)
    p.save()
    with pytest.raises(VectorStoreError):
        stale.save()
    original = snapshot.atomic

    def fail(path, data):
        if path == paths[1]:
            raise OSError("interrupted publish")
        original(path, data)

    monkeypatch.setattr(snapshot, "atomic", fail)
    with pytest.raises(VectorStoreError):
        p.save()
    assert FaissVectorStore.load(*paths).size == 1
    import json

    generation = json.loads(paths[1].read_bytes())["payload"]["generation"]
    (tmp_path / ("i.faiss." + generation)).write_bytes(b"bad")
    with pytest.raises(VectorStoreError):
        FaissVectorStore.load(*paths)


def test_sparse_threshold_and_unanswerable():
    p = pipeline(records(["Weight & Growth Tracking\nMonitor your pet's weight status."]))
    p.embedder.embed_query.return_value = np.array([[0.1948, 0.98084]], dtype="float32")
    for q in (
        "Is there weight tracking option?",
        "Can I monitor my pet's weight?",
        "wat is weight traking",
    ):
        assert p.retriever.retrieve(q, similarity_threshold=0.2).has_results
    assert not p.retriever.retrieve("Book a flight to Paris", similarity_threshold=0.2).has_results


def test_concurrent_publish_and_corruption(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    paths = tmp_path / "i.faiss", tmp_path / "meta.json"
    p = pipeline(records(["Chapter 1: Start"])).vector_store
    p.save(*paths)
    start = Barrier(2)

    def publish(i):
        db = FaissVectorStore.load(*paths)
        db.add_chunks(records(["Chapter 2: More"], str(i)), np.array([[1, 0]], dtype="float32"))
        start.wait(timeout=10)
        try:
            db.save()
        except VectorStoreError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(publish, [1, 2])) == [False, True]
    assert FaissVectorStore.load(*paths).size == 2
    paths[1].write_bytes(paths[1].read_bytes().replace(b"Start", b"Other"))
    with pytest.raises(VectorStoreError):
        FaissVectorStore.load(*paths)


def test_scoped_rankings_and_cache():
    p = pipeline(records(["alpha term"], "a") + records(["secret term"], "b"))
    hits = p.retriever.retrieve("secret term", document_ids={"a"}, similarity_threshold=-1)
    assert {r["document_id"] for r in hits.results} == {"a"}
    assert "secret" not in p.retriever._scope._bm25.postings
    p.vector_store.remove_document("a")
    assert not p.retriever.retrieve("alpha", document_ids={"a"}).has_results
    p.vector_store.add_chunks(records(["replacement text"], "a"), np.array([[1, 0]], dtype="float32"))
    assert (
        p.retriever.retrieve("replacement", document_ids={"a"}).results[0]["text"] == "replacement text"
    )


def test_unavailable_reranker_and_timeout():
    p = pipeline(records(["The code is ZX42."]))
    p.retriever.reranker = Mock()
    p.retriever.reranker.predict.side_effect = OSError()
    assert p.retriever.retrieve("ZX42", rerank=True).has_results
    p.generator.generate.side_effect = TimeoutError("secret")
    assert p.ask("Read page 1")["status"] == "timeout"


def test_hierarchy_and_no_fabrication():
    p = pipeline(
        records(
            [
                "Part 1: First\nChapter 1: Introduction\nSection 1.1: Overview\nSome details.",
                "Chapter 3: Closing\nChapter 2 is mentioned here.",
                "INDEX\nChapter 2: Phantom",
            ]
        )
    )
    doc = p.vector_store.structure["sample.pdf"]
    assert doc["sections"][2]["parent"] == doc["sections"][1]["section_id"]
    a = p.ask("List every chapter")
    assert a["identifiers"] == ["1", "3"] and a["status"] == "partial"
    assert p.ask("What is section 1.1?")["identifiers"] == ["1.1"]


def test_multipart_and_summary():
    p = pipeline(records(["Part of the document. " * 120 for _ in range(25)]))
    p.generator.generate.return_value.text = "The document has passages [S1]."
    a = p.ask("Summarize the entire document")
    assert a["coverage_note"] and len(a["sources"]) > 1
    a = p.ask("What is this passage? What is discussed?")
    assert a["route"]["intent"] == "MULTI_PART"


def test_scanned_page():
    import pymupdf

    with pymupdf.open() as doc:
        page = doc.new_page()
        image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), False)
        image.clear_with(130)
        page.insert_image(page.rect, pixmap=image)
        raw = doc.tobytes()
    pages, status = load_pdf_from_bytes(raw, "image.pdf")
    assert not pages and status.likely_scanned and status.metadata["ocr_required"] == [1]


def test_layout_coordinates_and_raw_text():
    import pymupdf

    with pymupdf.open() as doc:
        page = doc.new_page()
        for i, (x, y) in enumerate([(40, 90), (380, 110), (40, 210), (380, 240)]):
            page.insert_text((x, y), f"Block {i}")
        raw = doc.tobytes()
    baseline, _ = load_pdf_from_bytes(raw, "columns.pdf")
    pages, _ = load_pdf_from_bytes(raw, "columns.pdf", layout=True)
    assert pages[0]["original_text"] == baseline[0]["text"]
    assert len(pages[0]["blocks"]) == 4
    assert pages[0]["text"].index("Block 2") < pages[0]["text"].index("Block 1")


def test_count_claim_without_evidence():
    p = pipeline(records(["There are 23 chapters in this document."]))
    answer = p.ask("how many chapters?")
    assert answer["status"] == "partial"
    assert "23 chapters" in answer["answer"] and "0 distinct" not in answer["answer"]


def test_count_conflict():
    p = pipeline(records(["4 chapters\nChapter 1: Intro\nChapter 2: Methods\nChapter 3: Review"]))
    a = p.ask("Count chapters")
    assert a["status"] == "partial" and "3 distinct" in a["answer"] and "4 chapters" in a["answer"]


def test_printed_page():
    chunks = records(["Alpha", "Beta"])
    chunks[1]["page_label"] = "1"
    p = pipeline(chunks)
    p.generator.generate.return_value.text = "Beta [S1]."
    assert p.ask("What is on printed page 1?")["sources"][0]["page"] == 2


def test_same_batch_duplicate():
    rows = records(["Chapter 1: Summary"])
    p = pipeline(rows + rows)
    assert p.vector_store.size == 1


def test_negation_review():
    p = pipeline(records(["The clinic does not allow online booking."]))
    p.generator.generate.return_value.text = "The clinic allows online booking [S1]."
    result = p.ask("Read page 1")
    assert result["status"] == "needs_review" and "contradiction" in result["evidence_warnings"][0]


def test_rate_limit_before_stream(monkeypatch):
    from src.generator import OllamaGenerator

    g = OllamaGenerator()
    rejected = Mock(status_code=429, headers={"Retry-After": "0"})
    good = Mock(status_code=200)
    g.http.post = Mock(side_effect=[rejected, good])
    monkeypatch.setattr("src.generator.time.sleep", lambda seconds: None)
    assert g.stream_request("http://localhost", stream=True) is good
    rejected.close.assert_called_once()
