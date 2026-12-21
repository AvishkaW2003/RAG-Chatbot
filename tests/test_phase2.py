import pytest

from src.embeddings import EmbeddingGenerator
from src.rag_pipeline import RAGPipeline, _contextualize_retrieval_query
from tests.test_embeddings import FakeSentenceTransformer
from tests.test_pipeline import MockLLMGenerator, build_minimal_pdf_bytes
from tests import test_pipeline


@pytest.fixture
def pipeline(tmp_path):
    cfg = test_pipeline.TestEndToEndPipelineAndEvaluator()._make_config(tmp_path)
    rag = RAGPipeline(config=cfg, embedder=EmbeddingGenerator(model=FakeSentenceTransformer()),
                      generator=MockLLMGenerator(), auto_load_storage=False)
    for name, pages in [("alpha", ["Vaccination due in 7 days.", "Weight history is recorded."]),
                        ("beta", ["The clinic records appointments."])]:
        path = tmp_path / (name + ".pdf")
        path.write_bytes(build_minimal_pdf_bytes(pages))
        rag.index_pdfs([path], strategy="words")
    return rag


def test_full_coverage_and_page_scope(pipeline):
    result = pipeline.ask("Summarize alpha.pdf", top_k=1)
    assert result["question_type"] == "summary"
    assert [s["page"] for s in result["sources"]] == [1, 2]
    page = pipeline.ask("What is on page 1 of beta.pdf?")
    assert [s["source"] for s in page["sources"]] == ["beta.pdf"]
    assert not pipeline.ask("Read page 9")["sufficient_context"]
    assert pipeline.generator.calls == 2


def test_comparison(pipeline):
    pipeline.generator.canned_answer = "Vaccination due in 7 days [S1]. The clinic records appointments [S2]."
    result = pipeline.ask("Compare the two PDFs", top_k=1)
    assert result["question_type"] == "comparison"
    assert {s["source"] for s in result["cited_sources"]} == {"alpha.pdf", "beta.pdf"}
    assert not result["evidence_warnings"]


def test_numbered_followup():
    history = [{"role": "user", "content": "List all features"},
               {"role": "assistant", "content": "1. Records [S1]\n2. Weight tracking [S2]"}]
    query = _contextualize_retrieval_query("Explain the second one", history)
    assert "Weight tracking" in query and "Records" not in query and "[S2]" not in query


def test_streamed_verification(pipeline):
    answer = "Vaccination due in 70 days [S1]. The app supports GPS tracking."
    pipeline.generator.stream = lambda **kwargs: iter([answer[:15], answer[15:]])
    stream, result = pipeline.stream_ask("Read page 1 of alpha.pdf")
    assert "".join(stream) == answer
    assert len(result["evidence_warnings"]) == 2
    assert result["question_type"] == "page"


def test_no_score_in_fallback(pipeline):
    result = pipeline.ask("Can I fly?", similarity_threshold=1.2)
    assert "threshold" not in result["answer"]
    assert result["highest_similarity_score"] is not None
    assert not pipeline.generator.calls


def test_missing_and_named_pdf(pipeline):
    assert not pipeline.ask("Summarize absent.pdf")["sufficient_context"]
    result = pipeline.ask("What is in beta.pdf?")
    assert [s["source"] for s in result["sources"]] == ["beta.pdf"]


def test_long_context_disclosure(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline, "_effective_context_window", lambda: pipeline.config.max_tokens + 600)
    pipeline.vector_store.chunks[0]["text"] = "Long introduction. " * 100
    result = pipeline.ask("Summarize alpha.pdf")
    assert result["coverage_note"]
    assert len(result["sources"][0]["text"]) < 1900


def test_unsupported_acronym_and_list(pipeline):
    pipeline.generator.canned_answer = "Weight history includes GPS tracking [S2]."
    result = pipeline.ask("List all features")
    assert result["question_type"] == "list"
    assert any("GPS" in warning for warning in result["evidence_warnings"])


def test_compare_requires_two(pipeline):
    result = pipeline.ask("Compare both PDFs in alpha.pdf")
    assert not result["sufficient_context"]
    assert not pipeline.generator.calls
