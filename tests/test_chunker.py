"""Unit tests for text preprocessing and chunking modules."""

from __future__ import annotations

import pytest

from src.chunker import (
    DEFAULT_MODEL_MAX_TOKENS,
    SAFE_MAX_CONTENT_TOKENS,
    TokenizerAdapter,
    chunk_by_tokens,
    chunk_by_words,
    chunk_documents,
)
from src.preprocessing import clean_text, preprocess_documents


class TestPreprocessing:
    def test_clean_text_handles_empty_and_none(self) -> None:
        assert clean_text("") == ""
        assert clean_text("   \n\t  ") == ""
        assert clean_text(None) == ""

    def test_clean_text_normalizes_whitespace_and_preserves_meaning(self) -> None:
        raw = "Transformer\u00adbased   models\tuse  Self-Attention.\r\n\r\n\r\nDo NOT remove 'not', 99.5%, or C++!"
        cleaned = clean_text(raw)
        assert cleaned == "Transformerbased models use Self-Attention.\n\nDo NOT remove 'not', 99.5%, or C++!"

    def test_clean_text_rejoins_hyphenated_line_breaks(self) -> None:
        raw = "Retrieval-\nAugmented Generation uses embed-\ndings."
        cleaned = clean_text(raw)
        assert "embed-\ndings" not in cleaned
        assert "embeddings." in cleaned

    def test_preprocess_documents_drops_empty_pages(self) -> None:
        records = [
            {"document_id": "doc1", "source": "a.pdf", "page": 1, "text": "  Valid   text. "},
            {"document_id": "doc1", "source": "a.pdf", "page": 2, "text": "   \n  "},
        ]
        cleaned = preprocess_documents(records)
        assert len(cleaned) == 1
        assert cleaned[0]["text"] == "Valid text."
        # Original record should not be mutated
        assert records[0]["text"] == "  Valid   text. "


class TestChunker:
    def test_word_chunking_with_overlap(self) -> None:
        words = [f"w{i}" for i in range(1, 26)]
        text = " ".join(words)
        chunks = chunk_by_words(text, chunk_size=10, chunk_overlap=3)

        # Slices with step=7 over 25 words: [0:10], [7:17], [14:24], [21:25]
        assert len(chunks) == 4
        c0 = chunks[0].split()
        c1 = chunks[1].split()
        c2 = chunks[2].split()
        c3 = chunks[3].split()
        assert len(c0) == 10
        assert c0[-3:] == c1[:3]
        assert c1[-3:] == c2[:3]
        assert c2[-3:] == c3[:3]

    def test_token_chunking_with_overlap_and_custom_tokenizer(self) -> None:
        text = " ".join(f"tok{i}" for i in range(30))
        chunks = chunk_by_tokens(
            text,
            chunk_size=12,
            chunk_overlap=4,
            tokenizer=lambda s: s.split(),
        )
        assert len(chunks) >= 3
        assert chunks[0].split()[-4:] == chunks[1].split()[:4]

    def test_token_chunking_respects_model_max_length(self) -> None:
        text = " ".join(f"word{i}" for i in range(400))
        chunks = chunk_by_tokens(
            text,
            chunk_size=500,  # Exceeds 256 model max
            chunk_overlap=20,
            max_model_tokens=DEFAULT_MODEL_MAX_TOKENS,
            tokenizer=lambda s: s.split(),
        )
        assert len(chunks) >= 2
        for ch in chunks:
            assert len(ch.split()) <= SAFE_MAX_CONTENT_TOKENS

    def test_chunk_documents_preserves_metadata_and_positions(self) -> None:
        records = [
            {
                "document_id": "doc_abc",
                "source": "guide.pdf",
                "page": 1,
                "text": " ".join(f"term{i}" for i in range(35)),
            },
            {
                "document_id": "doc_abc",
                "source": "guide.pdf",
                "page": 2,
                "text": " ".join(f"next{i}" for i in range(25)),
            },
        ]
        adapter = TokenizerAdapter.__new__(TokenizerAdapter)
        adapter._hf_tokenizer = None
        adapter.using_fallback = True
        adapter.model_name = "fallback"

        chunks = chunk_documents(
            records,
            chunk_size=20,
            chunk_overlap=5,
            strategy="tokens",
            tokenizer=adapter,
        )
        assert len(chunks) >= 4
        positions = [c["chunk_position"] for c in chunks]
        assert positions == list(range(len(chunks)))
        assert len({c["chunk_id"] for c in chunks}) == len(chunks)
        for c in chunks:
            assert c["document_id"] == "doc_abc"
            assert c["source"] == "guide.pdf"
            assert c["page"] in {1, 2}
            assert c["text"]

    @pytest.mark.parametrize(
        ("size", "overlap"),
        [(0, 0), (-5, 0), (10, -1), (10, 10), (10, 15)],
    )
    def test_invalid_chunk_parameters_raise(self, size: int, overlap: int) -> None:
        with pytest.raises(ValueError):
            chunk_by_words("hello world foo bar", chunk_size=size, chunk_overlap=overlap)

    def test_empty_text_returns_no_chunks(self) -> None:
        assert chunk_by_words("", chunk_size=10, chunk_overlap=2) == []
        assert chunk_by_tokens("   ", chunk_size=10, chunk_overlap=2) == []
        assert chunk_documents([]) == []

    def test_token_chunking_preserves_original_casing_via_offsets(self) -> None:
        adapter = TokenizerAdapter.__new__(TokenizerAdapter)
        adapter._hf_tokenizer = None
        adapter.using_fallback = True
        adapter.model_name = "fallback"

        original = "Pet Health Passport uses FAISS, RAG, and QR-Code IDs!"
        chunks = chunk_by_tokens(original, chunk_size=20, chunk_overlap=2, tokenizer=adapter)
        assert chunks == [original]
