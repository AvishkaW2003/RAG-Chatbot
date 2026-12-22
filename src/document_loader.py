"""
PDF document loading and ingestion statistics module.

Extracts text page-by-page using PyPDF (`pypdf`), preserves document metadata,
computes deterministic document IDs for deduplication, handles corrupted or
encrypted PDFs gracefully, and detects likely scanned PDFs that may require OCR.
"""

from __future__ import annotations

import hashlib
import io
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Sequence

from pypdf import PdfReader
from pypdf.errors import PdfReadError

logger = logging.getLogger(__name__)

# Minimum non-whitespace character count below which a page is considered
# empty or potentially image-only (scanned).
MIN_TEXT_CHARS_FOR_NON_SCANNED = 20


@dataclass
class DocumentIngestionStatus:
    """Per-file ingestion outcome and diagnostics."""

    document_id: str
    source: str
    status: str  # "loaded", "empty", "encrypted", "corrupted", "error"
    total_pages: int = 0
    extracted_pages: int = 0
    empty_pages: int = 0
    total_characters: int = 0
    likely_scanned: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class IngestionReport:
    """Aggregated ingestion statistics across one or more PDF files."""

    records: list[dict[str, Any]] = field(default_factory=list)
    file_statuses: list[DocumentIngestionStatus] = field(default_factory=list)

    @property
    def total_files(self) -> int:
        return len(self.file_statuses)

    @property
    def loaded_files(self) -> int:
        return sum(1 for s in self.file_statuses if s.status == "loaded")

    @property
    def failed_files(self) -> int:
        return sum(1 for s in self.file_statuses if s.status in {"corrupted", "encrypted", "error"})

    @property
    def scanned_files(self) -> int:
        return sum(1 for s in self.file_statuses if s.likely_scanned)

    @property
    def total_pages(self) -> int:
        return sum(s.total_pages for s in self.file_statuses)

    @property
    def extracted_pages(self) -> int:
        return sum(s.extracted_pages for s in self.file_statuses)

    @property
    def empty_pages(self) -> int:
        return sum(s.empty_pages for s in self.file_statuses)

    @property
    def total_characters(self) -> int:
        return sum(s.total_characters for s in self.file_statuses)

    def summary(self) -> dict[str, Any]:
        """Return a serializable dictionary summarizing ingestion statistics."""
        return {
            "total_files": self.total_files,
            "loaded_files": self.loaded_files,
            "failed_files": self.failed_files,
            "scanned_files_detected": self.scanned_files,
            "total_pages": self.total_pages,
            "extracted_pages": self.extracted_pages,
            "empty_pages": self.empty_pages,
            "total_characters": self.total_characters,
            "files": [s.to_dict() for s in self.file_statuses],
        }


def compute_document_id(raw_bytes: bytes, source_name: str) -> str:
    """
    Generate a deterministic, collision-resistant document ID from file bytes.

    Using a content hash allows reliable duplicate detection even if the same
    PDF is uploaded multiple times or from different temporary paths.
    """
    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
    stem = Path(source_name).stem.strip().replace(" ", "_")[:32] or "document"
    return f"{stem}_{digest}"


def _extract_pdf_metadata(reader: PdfReader) -> dict[str, Any]:
    """Safely extract normalized metadata fields from a PyPDF PdfReader."""
    raw_meta = reader.metadata or {}
    metadata: dict[str, Any] = {}
    for key in ("/Title", "/Author", "/Subject", "/Creator", "/Producer", "/CreationDate"):
        val = raw_meta.get(key)
        if val is not None:
            clean_key = key.lstrip("/").lower()
            metadata[clean_key] = str(val).strip()
    return metadata


def _page_has_images(page: Any) -> bool:
    """Best-effort check whether a PDF page embeds raster images (hinting at scanned pages)."""
    try:
        images = getattr(page, "images", None)
        return bool(images) and len(images) > 0
    except Exception:
        return False


def load_pdf_from_bytes(
    raw_bytes: bytes,
    source_name: str,
    password: str | None = None,
    ocr_language: str = "",
    tables: bool = False,
    layout: bool = False,
) -> tuple[list[dict[str, Any]], DocumentIngestionStatus]:
    """
    Load and extract page-level records from PDF bytes.

    Args:
        raw_bytes: Raw binary contents of a PDF file.
        source_name: Original filename (e.g., "lecture_notes.pdf").
        password: Optional decryption password for encrypted PDFs.

    Returns:
        Tuple of (list of page record dicts, DocumentIngestionStatus).
    """
    source_name = Path(source_name.replace("\\", "/")).name
    if len(raw_bytes) > 50 * 1024 * 1024:
        raise ValueError("PDF exceeds 50 MiB.")
    if not raw_bytes:
        status = DocumentIngestionStatus(
            document_id=compute_document_id(b"", source_name),
            source=source_name,
            status="empty",
            error_message="PDF file is 0 bytes.",
        )
        return [], status

    document_id = compute_document_id(raw_bytes, source_name)

    try:
        reader = PdfReader(io.BytesIO(raw_bytes), strict=False)
    except (PdfReadError, Exception) as exc:
        logger.warning("Unreadable PDF")
        status = DocumentIngestionStatus(
            document_id=document_id,
            source=source_name,
            status="corrupted",
            error_message=f"Corrupted or unreadable PDF: {exc}",
        )
        return [], status

    if reader.is_encrypted:
        decrypted = False
        for candidate_pw in ([password] if password is not None else []) + [""]:
            try:
                if reader.decrypt(candidate_pw) > 0:
                    decrypted = True
                    break
            except Exception:
                continue
        if not decrypted:
            logger.warning("Encrypted PDF could not be decrypted.")
            status = DocumentIngestionStatus(
                document_id=document_id,
                source=source_name,
                status="encrypted",
                error_message="PDF is password-protected and could not be decrypted.",
            )
            return [], status

    try:
        total_pages = len(reader.pages)
    except Exception as exc:
        status = DocumentIngestionStatus(
            document_id=document_id,
            source=source_name,
            status="corrupted",
            error_message=f"Could not read page count: {exc}",
        )
        return [], status

    if total_pages > 1500:
        raise ValueError("PDF exceeds 1500 pages.")
    if total_pages == 0:
        status = DocumentIngestionStatus(
            document_id=document_id,
            source=source_name,
            status="empty",
            total_pages=0,
            error_message="PDF contains zero pages.",
        )
        return [], status

    pdf_metadata = _extract_pdf_metadata(reader)
    records: list[dict[str, Any]] = []
    empty_pages = 0
    pages_with_images_no_text = 0
    total_chars = 0

    issues = {"failed_pages": [], "ocr_required": [], "corrupt_pages": []}
    pdf_metadata.update(issues)
    try:
        labels = reader.page_labels if "/PageLabels" in reader.trailer["/Root"] else []
    except Exception:
        labels = []
    bookmarks = {}
    try:
        stack = list(reader.outline)
        while stack:
            node = stack.pop()
            if isinstance(node, list):
                stack.extend(node)
            else:
                bookmarks.setdefault(reader.get_destination_page_number(node) + 1, []).append(
                    str(node.title)
                )
    except Exception:
        pass
    enhanced = None
    if tables or ocr_language or layout:
        import pymupdf
        from src.workspace import enrich_page

        enhanced = pymupdf.open(stream=raw_bytes, filetype="pdf")
        if enhanced.needs_pass:
            enhanced.authenticate(password or "")

    for page_index, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            issues["failed_pages"].append(page_index)
            text = ""

        raw_text = text
        blocks = []
        if layout and enhanced is not None:
            try:
                blocks = [
                    {"bbox": list(b[:4]), "text": b[4]}
                    for b in enhanced[page_index - 1].get_text("blocks")
                    if b[6] == 0 and b[4].strip()
                ]
                if blocks:
                    from src.workspace import layout_text

                    text = layout_text(blocks, enhanced[page_index - 1].rect.width)
            except (RuntimeError, ValueError, IndexError):
                issues["failed_pages"].append(page_index)

        needs_ocr = not text.strip() and _page_has_images(page)
        if needs_ocr:
            issues["ocr_required"].append(page_index)
        if enhanced is not None:
            try:
                text = enrich_page(enhanced[page_index - 1], text, ocr_language, tables)
            except Exception:
                issues["failed_pages"].append(page_index)
        if "\ufffd" in text or "\x00" in text:
            issues["corrupt_pages"].append(page_index)
        if total_chars + len(text) > 15_000_000:
            raise ValueError("Extracted text exceeds the document limit.")
        stripped_len = len(text.strip())
        if stripped_len == 0:
            empty_pages += 1
            if _page_has_images(page):
                pages_with_images_no_text += 1
            continue

        if stripped_len < MIN_TEXT_CHARS_FOR_NON_SCANNED and _page_has_images(page):
            pages_with_images_no_text += 1

        total_chars += len(text)
        records.append(
            {
                "document_id": document_id,
                "source": source_name,
                "page": page_index,
                "text": text,
                "original_text": raw_text or text,
                "blocks": blocks,
                "bookmarks": bookmarks.get(page_index, []),
                "page_label": labels[page_index - 1] if page_index <= len(labels) else None,
                "provenance": "layout"
                if blocks
                else "ocr"
                if not raw_text.strip()
                else "pypdf+tables"
                if tables
                else "pypdf",
                "metadata": {
                    **pdf_metadata,
                    "total_pages": total_pages,
                },
            }
        )

    if enhanced is not None:
        enhanced.close()

    likely_scanned = (len(records) == 0 and total_pages > 0) or (
        pages_with_images_no_text > 0 and len(records) <= empty_pages
    )

    for record in records:
        record["coverage"] = {"pages": total_pages, "read": len(records), **issues}
    if len(records) == 0:
        file_status_label = "empty"
        err_msg = (
            "No extractable text found; PDF appears to be scanned and may require OCR."
            if likely_scanned
            else "No extractable text found in PDF."
        )
    else:
        file_status_label = "loaded"
        err_msg = None

    status = DocumentIngestionStatus(
        document_id=document_id,
        source=source_name,
        status=file_status_label,
        total_pages=total_pages,
        extracted_pages=len(records),
        empty_pages=empty_pages,
        total_characters=total_chars,
        likely_scanned=likely_scanned,
        metadata=pdf_metadata,
        error_message=err_msg,
    )
    return records, status


def load_pdf_file(
    file_path: str | Path, password: str | None = None, ocr_language="", tables=False, layout=False
) -> tuple[list[dict[str, Any]], DocumentIngestionStatus]:
    """Load a single PDF from a filesystem path."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        status = DocumentIngestionStatus(
            document_id=compute_document_id(b"", path.name),
            source=path.name,
            status="error",
            error_message=f"File not found: {path}",
        )
        return [], status

    if path.stat().st_size > 50 * 1024 * 1024:
        raise ValueError("PDF exceeds 50 MiB.")
    raw_bytes = path.read_bytes()
    return load_pdf_from_bytes(
        raw_bytes=raw_bytes,
        source_name=path.name,
        password=password,
        ocr_language=ocr_language,
        tables=tables,
        layout=layout,
    )


def load_pdfs(
    sources: Sequence[str | Path | BinaryIO],
    password: str | None = None,
    ocr_language: str = "",
    tables: bool = False,
    layout: bool = False,
) -> IngestionReport:
    """
    Load one or multiple PDF files from file paths or binary file-like objects
    (such as Streamlit `UploadedFile` instances).

    Args:
        sources: Sequence of file paths or binary file objects with `.read()`.
        password: Optional password applied to encrypted PDFs.

    Returns:
        IngestionReport containing all extracted page records and per-file stats.
    """
    report = IngestionReport()

    if len(sources) > 20:
        raise ValueError("Choose at most 20 files per upload.")
    for item in sources:
        if isinstance(item, (str, Path)):
            records, status = load_pdf_file(
                item, password=password, ocr_language=ocr_language, tables=tables, layout=layout
            )
        elif hasattr(item, "read"):
            name = getattr(item, "name", "uploaded.pdf")
            if hasattr(item, "seek"):
                item.seek(0)
            raw_bytes = item.read(50 * 1024 * 1024 + 1)
            if isinstance(raw_bytes, str):
                raw_bytes = raw_bytes.encode("utf-8", errors="ignore")
            records, status = load_pdf_from_bytes(
                raw_bytes=raw_bytes,
                source_name=Path(name).name,
                password=password,
                ocr_language=ocr_language,
                tables=tables,
                layout=layout,
            )
        else:
            status = DocumentIngestionStatus(
                document_id="invalid_input",
                source=str(item),
                status="error",
                error_message="Unsupported PDF source type.",
            )
            records = []

        report.records.extend(records)
        report.file_statuses.append(status)

    logger.info(
        "Ingested %d/%d PDFs (%d extracted pages, %d empty pages, %d likely scanned).",
        report.loaded_files,
        report.total_files,
        report.extracted_pages,
        report.empty_pages,
        report.scanned_files,
    )
    return report
