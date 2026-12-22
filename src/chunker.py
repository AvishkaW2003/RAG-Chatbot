"""
Document text chunking module.

Supports both:
1. Token-based chunking (default): Splits text using the embedding model's
   tokenizer (or a deterministic fallback tokenizer if offline) so chunk
   lengths directly align with the Transformer's token budget.
2. Fixed-size word-based chunking: Splits text by whitespace-delimited words.

Both strategies support configurable overlap and preserve full provenance
metadata (`chunk_id`, `document_id`, `source`, `page`, `chunk_position`).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Literal

logger = logging.getLogger(__name__)

# all-MiniLM-L6-v2 accepts up to 256 tokens including [CLS] and [SEP].
DEFAULT_MODEL_MAX_TOKENS = 256
SAFE_MAX_CONTENT_TOKENS = DEFAULT_MODEL_MAX_TOKENS - 2  # 254 content tokens

# Regex fallback tokenizer: splits words and punctuation tokens similarly to
# basic pre-tokenization when a HuggingFace tokenizer cannot be loaded.
_FALLBACK_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass
class ChunkConfig:
    """Configuration for document chunking."""

    chunk_size: int = 200
    chunk_overlap: int = 40
    strategy: Literal["tokens", "words"] = "tokens"
    max_model_tokens: int = DEFAULT_MODEL_MAX_TOKENS
    enforce_model_limit: bool = True

    def validate(self) -> tuple[int, int]:
        """Validate chunk parameters and clamp token chunk size to model limits."""
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}.")
        if self.chunk_overlap < 0:
            raise ValueError(f"chunk_overlap cannot be negative, got {self.chunk_overlap}.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be strictly smaller than "
                f"chunk_size ({self.chunk_size}) so the sliding window advances."
            )

        effective_size = self.chunk_size
        if self.strategy == "tokens" and self.enforce_model_limit:
            max_allowed = max(1, self.max_model_tokens - 2)
            if effective_size > max_allowed:
                logger.warning(
                    "Requested chunk_size=%d exceeds embedding model limit (%d content tokens). "
                    "Clamping chunk_size to %d.",
                    effective_size,
                    max_allowed,
                    max_allowed,
                )
                effective_size = max_allowed

        effective_overlap = min(self.chunk_overlap, effective_size - 1)
        return effective_size, effective_overlap


class TokenizerAdapter:
    """
    Wrapper around a HuggingFace tokenizer with a clean offline fallback.

    Using the exact WordPiece tokenizer of `all-MiniLM-L6-v2` ensures token
    counts match what the Transformer actually sees; when running offline or
    in isolated unit tests without cached model files, it gracefully falls
    back to a deterministic regex token splitter.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._hf_tokenizer: Any = None
        self.using_fallback: bool = False
        self._load_tokenizer()

    def _load_tokenizer(self) -> None:
        try:
            from transformers import AutoTokenizer

            self._hf_tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            self.using_fallback = False
        except Exception:
            try:
                from transformers import AutoTokenizer

                self._hf_tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.using_fallback = False
            except Exception as exc:
                logger.info(
                    "Using deterministic fallback tokenizer (%s unavailable locally: %s).",
                    self.model_name,
                    exc,
                )
                self._hf_tokenizer = None
                self.using_fallback = True

    def encode_with_offsets(self, text: str) -> tuple[list[Any], list[tuple[int, int]]]:
        """
        Encode text into tokens along with character (start, end) offsets in the
        original string so chunk slices preserve original casing and punctuation.
        """
        if not text:
            return [], []
        if self._hf_tokenizer is not None and getattr(self._hf_tokenizer, "is_fast", False):
            encoded = self._hf_tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False,
                verbose=False,
            )
            return list(encoded["input_ids"]), [tuple(pair) for pair in encoded["offset_mapping"]]
        if self._hf_tokenizer is not None:
            return self._hf_tokenizer.encode(text, add_special_tokens=False), []

        tokens: list[str] = []
        offsets: list[tuple[int, int]] = []
        for match in _FALLBACK_TOKEN_RE.finditer(text):
            tokens.append(match.group(0))
            offsets.append((match.start(), match.end()))
        return tokens, offsets

    def encode(self, text: str) -> list[Any]:
        """Encode text into token IDs (HF) or token strings (fallback)."""
        tokens, _ = self.encode_with_offsets(text)
        return tokens

    def slice_text(
        self,
        text: str,
        tokens: list[Any],
        offsets: list[tuple[int, int]],
        start: int,
        end: int,
    ) -> str:
        """
        Extract the chunk text for `tokens[start:end]`, preferring exact character
        spans from `text` so original casing, acronyms, and formatting stay intact.
        """
        if offsets and end > start:
            valid_spans = [offsets[i] for i in range(start, end) if offsets[i][1] > offsets[i][0]]
            if valid_spans:
                char_start = valid_spans[0][0]
                char_end = valid_spans[-1][1]
                return text[char_start:char_end].strip()
        return self.decode(tokens[start:end])

    def decode(self, tokens: list[Any]) -> str:
        """Decode a slice of tokens back into readable text."""
        if not tokens:
            return ""
        if self._hf_tokenizer is not None:
            return self._hf_tokenizer.decode(
                tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True
            ).strip()
        # Reconstruct spacing cleanly for fallback regex tokens
        text = " ".join(tokens)
        text = re.sub(r"\s+([.,!?;:%)\]}])", r"\1", text)
        text = re.sub(r"([(\[{])\s+", r"\1", text)
        return text.strip()


_TOKENIZER_CACHE: dict[str, TokenizerAdapter] = {}


def get_tokenizer(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> TokenizerAdapter:
    """Return a cached TokenizerAdapter instance for `model_name`."""
    if model_name not in _TOKENIZER_CACHE:
        _TOKENIZER_CACHE[model_name] = TokenizerAdapter(model_name=model_name)
    return _TOKENIZER_CACHE[model_name]


def _sliding_window_slices(length: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Compute (start, end) slice indices for a sliding window over `length` items."""
    if length == 0:
        return []
    if length <= size:
        return [(0, length)]

    step = size - overlap
    slices: list[tuple[int, int]] = []
    start = 0
    while start < length:
        end = min(start + size, length)
        slices.append((start, end))
        if end == length:
            break
        start += step
    return slices


def chunk_by_words(
    text: str,
    chunk_size: int = 200,
    chunk_overlap: int = 40,
) -> list[str]:
    """
    Split text into fixed-size word chunks with overlap.

    Args:
        text: Preprocessed input text.
        chunk_size: Maximum number of words per chunk.
        chunk_overlap: Number of overlapping words between consecutive chunks.

    Returns:
        List of non-empty chunk strings.
    """
    if not text or not text.strip():
        return []

    cfg = ChunkConfig(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strategy="words",
        enforce_model_limit=False,
    )
    eff_size, eff_overlap = cfg.validate()

    words = text.split()
    chunks: list[str] = []
    for start, end in _sliding_window_slices(len(words), eff_size, eff_overlap):
        chunk_str = " ".join(words[start:end]).strip()
        if chunk_str:
            chunks.append(chunk_str)
    return chunks


def chunk_by_tokens(
    text: str,
    chunk_size: int = 200,
    chunk_overlap: int = 40,
    max_model_tokens: int = DEFAULT_MODEL_MAX_TOKENS,
    tokenizer: TokenizerAdapter | Callable[[str], list[Any]] | None = None,
) -> list[str]:
    """
    Split text into token-bounded chunks with overlap.

    Respects the embedding model's maximum sequence length so chunks are not
    silently truncated during embedding generation.
    """
    if not text or not text.strip():
        return []

    cfg = ChunkConfig(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strategy="tokens",
        max_model_tokens=max_model_tokens,
        enforce_model_limit=True,
    )
    eff_size, eff_overlap = cfg.validate()

    if tokenizer is None:
        adapter = get_tokenizer()
        tokens, offsets = adapter.encode_with_offsets(text)
        slice_fn = lambda s, e: adapter.slice_text(text, tokens, offsets, s, e)
    elif isinstance(tokenizer, TokenizerAdapter):
        tokens, offsets = tokenizer.encode_with_offsets(text)
        slice_fn = lambda s, e: tokenizer.slice_text(text, tokens, offsets, s, e)
    else:
        # Custom callable tokenizer for testing
        tokens = tokenizer(text)
        slice_fn = lambda s, e: " ".join(str(t) for t in tokens[s:e]).strip()

    chunks: list[str] = []
    if tokenizer is not None and not isinstance(tokenizer, TokenizerAdapter):
        offsets = []
    start = 0
    while start < len(tokens):
        end = min(start + eff_size, len(tokens))
        if end < len(tokens) and offsets:
            # Keep paragraphs and sentences intact near the end of a window.
            lower = start + max(eff_overlap + 1, int(eff_size * 0.75))
            for i in range(end, lower, -1):
                if "\n\n" in text[offsets[i - 1][1] : offsets[i][0]] or text[
                    offsets[i - 1][0] : offsets[i - 1][1]
                ].endswith((".", "!", "?")):
                    end = i
                    break
        chunk_str = slice_fn(start, end).strip()
        if chunk_str:
            chunks.append(chunk_str)
        if end == len(tokens):
            break
        start = end - eff_overlap
    return chunks


_HEADING = re.compile(
    r"(?m)^(?=(?:#{1,6}[ \t]+|(?:\d+\.)*\d+[.)][ \t]+[A-Z]|"
    r"\d+(?:\.\d+)+[ \t]+[A-Z]|[A-Z][A-Z &/-]{3,}$)[^\n]{0,100}$)"
)


def _section_records(records):
    """
    Keep numbered, Markdown and uppercase headings with their page-local body,
    coalescing tiny standalone heading stubs with the next section so 1-word
    headers do not become isolated chunks.
    """
    for record in records:
        text = record.get("text") or ""
        parts = [s.strip() for s in _HEADING.split(text) if s.strip()]
        if not parts:
            continue
        merged: list[str] = []
        pending = ""
        for part in parts:
            combined = f"{pending}\n{part}".strip() if pending else part
            # Keep short single-line heading/TOC stubs attached to the following body.
            if len(combined.splitlines()) <= 3 and len(combined.split()) <= 5 and part != parts[-1]:
                pending = combined
                continue
            merged.append(combined)
            pending = ""
        if pending:
            if merged:
                merged[-1] = f"{merged[-1]}\n{pending}".strip()
            else:
                merged.append(pending)
        for section in merged:
            yield dict(record, text=section, page_text=text)


def chunk_documents(
    records: list[dict[str, Any]],
    chunk_size: int = 200,
    chunk_overlap: int = 40,
    strategy: Literal["tokens", "words"] = "tokens",
    max_model_tokens: int = DEFAULT_MODEL_MAX_TOKENS,
    tokenizer: TokenizerAdapter | None = None,
) -> list[dict[str, Any]]:
    """
    Divide preprocessed page records into overlapping chunks with full metadata.

    Each returned chunk dictionary preserves:
    - chunk_id: Unique deterministic chunk identifier.
    - document_id: Source document hash ID.
    - source: Source PDF filename.
    - page: 1-based page number.
    - text: Chunk text content.
    - chunk_position: 0-based sequential position of this chunk within the document.
    - word_count: Number of whitespace-delimited words in the chunk.
    - token_count: Number of tokens (when using token-based chunking).
    """
    if not records:
        return []

    cfg = ChunkConfig(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strategy=strategy,
        max_model_tokens=max_model_tokens,
        enforce_model_limit=(strategy == "tokens"),
    )
    eff_size, eff_overlap = cfg.validate()

    adapter = tokenizer or (get_tokenizer() if strategy == "tokens" else None)

    all_chunks: list[dict[str, Any]] = []
    seen_pages = set()
    doc_chunk_counters: dict[str, int] = {}

    for record in _section_records(records):
        text = record.get("text", "")
        if not text or not str(text).strip():
            continue

        doc_id = str(record["document_id"])
        source = str(record["source"])
        page = int(record["page"])

        if strategy == "tokens":
            assert adapter is not None
            chunk_texts = chunk_by_tokens(
                text=text,
                chunk_size=eff_size,
                chunk_overlap=eff_overlap,
                max_model_tokens=max_model_tokens,
                tokenizer=adapter,
            )
        elif strategy == "words":
            chunk_texts = chunk_by_words(
                text=text,
                chunk_size=eff_size,
                chunk_overlap=eff_overlap,
            )
        else:
            raise ValueError(f"Unsupported chunking strategy: '{strategy}'. Use 'tokens' or 'words'.")

        for chunk_text in chunk_texts:
            pos = doc_chunk_counters.get(doc_id, 0)
            doc_chunk_counters[doc_id] = pos + 1

            token_count = (
                len(adapter.encode(chunk_text)) if adapter is not None else len(chunk_text.split())
            )
            chunk_id = f"{doc_id}_p{page}_c{pos}"

            all_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": doc_id,
                    "source": source,
                    "page": page,
                    "text": chunk_text,
                    **(
                        {
                            "page_text": record["page_text"],
                            "original_text": record.get("original_text", record["page_text"]),
                        }
                        if (doc_id, page) not in seen_pages
                        else {}
                    ),
                    "chunk_position": pos,
                    "page_label": record.get("page_label"),
                    "provenance": record.get("provenance", "text"),
                    "paragraph_position": record["page_text"].find(chunk_text),
                    "coverage": record.get("coverage", {}),
                    "word_count": len(chunk_text.split()),
                    "token_count": token_count,
                }
            )
            seen_pages.add((doc_id, page))

    logger.info(
        "Created %d chunks from %d page records (strategy=%s, size=%d, overlap=%d).",
        len(all_chunks),
        len(records),
        strategy,
        eff_size,
        eff_overlap,
    )
    return all_chunks
