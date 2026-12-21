import json
import numpy as np
import pymupdf

from src.document_loader import load_pdf_from_bytes
from src.vector_store import FaissVectorStore
from src.workspace import preview, save_chat, enrich_page


def test_pdf_preview_and_table():
    with pymupdf.open() as doc:
        page = doc.new_page()
        for x in (50, 150, 250):
            page.draw_line((x, 50), (x, 150))
        for y in (50, 100, 150):
            page.draw_line((50, y), (250, y))
        for x, y, word in [(60, 80, "Name"), (160, 80, "Age"), (60, 130, "Max"), (160, 130, "5")]:
            page.insert_text((x, y), word)
        raw = doc.tobytes()
    records, _ = load_pdf_from_bytes(raw, "pets.pdf", tables=True)
    assert "Max | 5" in records[0]["text"]
    png, found = preview(raw, 1, "Max")
    assert found and png.startswith(b"\x89PNG")
    assert not preview(raw, 1, "missing")[1]


def test_ocr_only_on_empty_pages():
    from unittest.mock import Mock
    page = Mock()
    page.get_text.return_value = "recognized"
    assert enrich_page(page, "native", "eng", False) == "native"
    page.get_textpage_ocr.assert_not_called()
    assert enrich_page(page, "", "eng", False) == "recognized"


def test_chat(tmp_path):
    path = tmp_path / "history.json"
    messages = [{"role": "user", "content": "caf\u00e9"}]
    save_chat(path, messages)
    assert json.loads(path.read_text(encoding="utf8")) == messages
    save_chat(path, [])
    assert not path.exists()


def test_remove(tmp_path):
    paths = tmp_path / "i.faiss", tmp_path / "m.json"
    store = FaissVectorStore(2, *paths)
    store.add_chunks([dict(document_id=d, chunk_id=d) for d in "ab"], np.eye(2, dtype="float32"))
    assert store.remove_document("a") == 1
    restored = FaissVectorStore.load(*paths)
    assert restored.chunks[0]["document_id"] == "b"
    np.testing.assert_allclose(restored.index.reconstruct(0), [0, 1])
    assert restored.remove_document("b") == 1
    assert not any(p.exists() for p in paths)
