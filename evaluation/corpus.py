"""Local generated fixtures. No third-party document text is included."""

import pymupdf


def manual(missing=(), size=48, label="Law"):
    ids = [i for i in range(1, size + 1) if i not in missing]
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text(
            (30, 30),
            f"Contents\n{size} {label.lower()}s\n"
            + "\n".join(f"{label} {i}: Topic {i} .... {i + 1}" for i in ids),
            fontsize=9,
        )
        for i in ids:
            doc.new_page().insert_text(
                (40, 60), f"{label} {i}: Topic {i}\nThe purpose of item {i} is explained here."
            )
        for _ in range(5):
            doc.new_page().insert_text(
                (40, 60), "INDEX\nSee also " + label + " 3 and " + label + " 7.\n" * 8
            )
        return doc.tobytes()


def records(texts, name="sample.pdf"):
    return [
        dict(document_id=name, source=name, page=i, chunk_id=f"{name}-{i}", text=t)
        for i, t in enumerate(texts, 1)
    ]
