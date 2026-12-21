"""Optional PDF processing and local conversation storage."""
import json
from tempfile import NamedTemporaryFile


def save_chat(path, messages):
    if not messages:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as f:
        json.dump(messages, f, ensure_ascii=False)
    from pathlib import Path
    Path(f.name).replace(path)


def enrich_page(page, text, language, tables):
    if language and not text.strip():
        layer = page.get_textpage_ocr(language=language, dpi=200, full=True)
        text = page.get_text(textpage=layer)
    if tables:
        for table in page.find_tables(strategy="lines_strict").tables:
            rows = table.extract()
            # Grid detection can introduce completely empty spacer columns.
            active = {i for row in rows for i, cell in enumerate(row) if (cell or "").strip()}
            for row in rows:
                text += "\n" + " | ".join((cell or "").replace("\n", " ") for i, cell in enumerate(row) if i in active)
    return text


def preview(raw, number, passage):
    import pymupdf
    with pymupdf.open(stream=raw, filetype="pdf") as doc:
        page = doc[number - 1]
        words = passage.split()
        matches = []
        for i in range(0, min(len(words), 240), 8):
            group = words[i:i+8]
            if len(group) >= 3 or len(words) < 3:
                matches.extend(page.search_for(" ".join(group)))
        if matches:
            page.add_highlight_annot(matches)
        scale = min(2, 1800 / max(page.rect.width, page.rect.height))
        return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).tobytes("png"), bool(matches)
