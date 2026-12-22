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
                text += "\n" + " | ".join(
                    (cell or "").replace("\n", " ") for i, cell in enumerate(row) if i in active
                )
    return text


def preview(raw, number, passage):
    import pymupdf

    with pymupdf.open(stream=raw, filetype="pdf") as doc:
        page = doc[number - 1]
        words = passage.split()
        matches = []
        for i in range(0, min(len(words), 240), 8):
            group = words[i : i + 8]
            if len(group) >= 3 or len(words) < 3:
                matches.extend(page.search_for(" ".join(group)))
        if matches:
            page.add_highlight_annot(matches)
        scale = min(2, 1800 / max(page.rect.width, page.rect.height))
        return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).tobytes("png"), bool(matches)


def layout_text(blocks, width):
    """Read separated columns in order, retaining any full-width header or footer."""
    mid = width / 2
    left = [b for b in blocks if b["bbox"][2] <= mid]
    right = [b for b in blocks if b["bbox"][0] >= mid]

    def position(b):
        return b["bbox"][1], b["bbox"][0]

    if len(left) >= 2 and len(right) >= 2:
        wide = sorted([b for b in blocks if b["bbox"][0] < mid < b["bbox"][2]], key=position)
        ordered = []
        top = -float("inf")
        for boundary in wide + [None]:
            bottom = position(boundary)[0] if boundary else float("inf")
            for column in (left, right):
                ordered.extend(
                    sorted([b for b in column if top <= position(b)[0] < bottom], key=position)
                )
            if boundary:
                ordered.append(boundary)
            top = bottom
    else:
        ordered = sorted(blocks, key=position)
    return "\n".join(b["text"].strip() for b in ordered)
