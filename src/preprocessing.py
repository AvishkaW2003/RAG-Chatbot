"""
Text preprocessing utilities for extracted PDF text.

Transformer-based embedding models (such as all-MiniLM-L6-v2) rely on natural
word order, casing cues, punctuation, and function words ("not", "before",
"without") to encode semantics. Therefore, this module deliberately avoids
aggressive normalization like stopword removal, stemming, or lowercasing,
focusing instead on cleaning extraction artifacts while preserving meaning.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

# Match horizontal whitespace runs (spaces, tabs, non-breaking spaces)
_HORIZONTAL_WS_RE = re.compile(r"[^\S\n]+")
# Match 3 or more consecutive newlines so paragraph boundaries remain intact
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")
# Match soft hyphen / zero-width characters introduced by some PDF generators
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\ufeff\u00ad]")
# Rejoin words hyphenated across a line break (e.g., "trans-\nformer" -> "transformer")
_LINEBREAK_HYPHEN_RE = re.compile(r"([A-Za-z])-\n([A-Za-z])")


def repair_unicode(text):
    """Repair only reversible UTF-8 sequences misread as single-byte text."""
    def fix(m):
        for encoding in ("cp1252", "latin1"):
            try:
                return m[0].encode(encoding).decode("utf8")
            except UnicodeError:
                pass
        return m[0]
    return re.sub(r"[\xc2\xc3][^\s]|\xe2[^\s]{2}|\xf0[^\s]{3}", fix, text)


def clean_text(text: str | None) -> str:
    """
    Clean PDF-extracted text while preserving punctuation, casing, and semantics.

    Steps performed:
    1. Handle None / empty inputs safely.
    2. Normalize Unicode compatibility characters (NFKC) so ligatures like
       'ﬁ' become 'fi'.
    3. Remove invisible zero-width and soft-hyphen characters.
    4. Normalize Windows/legacy line endings (\\r\\n, \\r) to \\n.
    5. Rejoin words broken across line endings by hyphenation.
    6. Collapse repeated horizontal spaces/tabs on each line.
    7. Collapse excessive blank lines (3+ newlines -> 2 newlines).
    """
    if not text or not isinstance(text, str):
        return ""

    normalized = unicodedata.normalize("NFKC", repair_unicode(text))
    normalized = _INVISIBLE_CHARS_RE.sub("", normalized)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _LINEBREAK_HYPHEN_RE.sub(r"\1\2", normalized)

    cleaned_lines: list[str] = []
    for line in normalized.split("\n"):
        collapsed = _HORIZONTAL_WS_RE.sub(" ", line).strip()
        cleaned_lines.append(collapsed)

    joined = "\n".join(cleaned_lines)
    joined = _EXCESS_NEWLINES_RE.sub("\n\n", joined).strip()
    return joined


def preprocess_documents(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Apply `clean_text` to a list of extracted page records and drop empty pages.

    Returns a new list of shallow-copied records so input records are not mutated
    unexpectedly.
    """
    cleaned_records: list[dict[str, Any]] = []
    for record in records:
        cleaned = clean_text(record.get("text", ""))
        if not cleaned:
            continue
        updated = dict(record)
        updated.setdefault("original_text", record["text"])
        updated["text"] = cleaned
        cleaned_records.append(updated)
    return cleaned_records
