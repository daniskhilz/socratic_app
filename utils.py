"""Text extraction, chunking and relevance selection (no heavy dependencies)."""

from __future__ import annotations

import hashlib
import io
import re
from collections import Counter
from dataclasses import dataclass

from pypdf import PdfReader

MAX_UPLOAD_MB = 50  # keep in sync with maxUploadSize in .streamlit/config.toml
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_PDF_PAGES = 600
MAX_TEXT_CHARS = 3_000_000
MIN_CHARS_PER_PAGE = 20  # below this average a PDF is treated as scanned
DEFAULT_CHUNK_CHARS = 1500

_STOPWORDS = frozenset(
    "the and for are but not you all can had her was one our out has have this that with from "
    "they will would there their what about which when where who whom how why into than then "
    "them these those been being were your its also such some any each other more most".split()
)
_WORD_RE = re.compile(r"[a-zA-Z0-9_]{3,}")
_PROMPT_TAG_RE = re.compile(
    r"<(/?\s*(?:source_material|student_answer|question|assignment|topic|history|previous_reply|previous_questions))",
    re.IGNORECASE,
)


class ExtractionError(Exception):
    """Raised with a student-friendly message when a file cannot be read."""


@dataclass(frozen=True)
class Extracted:
    """Result of reading an uploaded file or pasted text."""

    text: str
    pages: int
    truncated: bool = False


def clean_text(text: str) -> str:
    """Normalise whitespace and drop control characters."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf(data: bytes) -> Extracted:
    """Extract text from PDF bytes.

    Raises:
        ExtractionError: For oversize, unreadable, encrypted or scanned (no text) PDFs.
    """
    if len(data) > MAX_UPLOAD_BYTES:
        raise ExtractionError(f"That file is larger than {MAX_UPLOAD_MB} MB. Please upload a smaller one.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ExtractionError("This PDF is password protected. Please upload an unlocked copy.")
        total_pages = len(reader.pages)
        parts: list[str] = []
        for page in reader.pages[:MAX_PDF_PAGES]:
            parts.append(page.extract_text() or "")
    except ExtractionError:
        raise
    except Exception:
        raise ExtractionError("Could not read this PDF. It may be corrupted.") from None

    text = clean_text("\n\n".join(parts))
    if total_pages == 0 or len(text) < MIN_CHARS_PER_PAGE * min(total_pages, MAX_PDF_PAGES):
        raise ExtractionError(
            "No readable text found. This looks like a scanned PDF (images only). "
            "Please upload a text-based PDF or paste the text instead."
        )
    truncated = total_pages > MAX_PDF_PAGES or len(text) > MAX_TEXT_CHARS
    return Extracted(text[:MAX_TEXT_CHARS], min(total_pages, MAX_PDF_PAGES), truncated)


def extract_txt(data: bytes) -> Extracted:
    """Decode plain-text bytes (UTF-8, falling back to latin-1)."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise ExtractionError(f"That file is larger than {MAX_UPLOAD_MB} MB. Please upload a smaller one.")
    try:
        raw = data.decode("utf-8")
    except UnicodeDecodeError:
        raw = data.decode("latin-1")
    return extract_pasted(raw)


def extract_pasted(raw: str) -> Extracted:
    """Clean pasted text and apply the size limit.

    Raises:
        ExtractionError: If nothing usable remains.
    """
    text = clean_text(raw or "")
    if len(text) < 50:
        raise ExtractionError("Please provide at least a few sentences of material (50+ characters).")
    pages = max(1, round(len(text) / 3000))
    return Extracted(text[:MAX_TEXT_CHARS], pages, len(text) > MAX_TEXT_CHARS)


def text_hash(text: str) -> str:
    """Stable SHA-256 hex digest used as a cache key."""
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def chunk_text(text: str, size: int = DEFAULT_CHUNK_CHARS) -> list[str]:
    """Split ``text`` into paragraph-aware chunks of at most ``size`` characters."""
    if size < 50:
        raise ValueError("chunk size too small")
    chunks: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) > size:
            flush()
            for start in range(0, len(para), size):
                piece = para[start : start + size].strip()
                if piece:
                    chunks.append(piece)
            continue
        if current and len(current) + 2 + len(para) > size:
            flush()
        current = f"{current}\n\n{para}" if current else para
    flush()
    return chunks


def keywords(query: str) -> list[str]:
    """Lower-cased content words from ``query`` (stopwords removed, de-duplicated)."""
    seen: dict[str, None] = {}
    for word in _WORD_RE.findall((query or "").lower()):
        if word not in _STOPWORDS:
            seen.setdefault(word)
    return list(seen)


def _even_sample(chunks: list[str], budget: int, size: int, offset: int = 0) -> list[int]:
    """Pick chunk indices spread evenly across the document.

    ``offset`` shifts every pick forward so repeated runs on the same long document
    read different sections (it wraps around, so every offset is valid).
    """
    slots = max(1, budget // max(size, 1))
    if len(chunks) <= slots:
        return list(range(len(chunks)))
    step = len(chunks) / slots
    shift = offset % max(1, int(step))
    return sorted({(int(i * step) + shift) % len(chunks) for i in range(slots)})


def select_relevant(
    text: str,
    query: str = "",
    max_chars: int = 15_000,
    chunk_size: int = DEFAULT_CHUNK_CHARS,
    offset: int = 0,
) -> str:
    """Return at most ``max_chars`` of the most relevant text, in original order.

    Chunks are ranked by keyword overlap with ``query`` (term frequency capped at 3 per
    keyword). With no query, or no overlap at all, chunks are sampled evenly across the
    document so the whole material is represented; ``offset`` rotates which chunks are
    sampled so a repeat run on long material covers different sections.
    """
    text = text or ""
    if len(text) <= max_chars:
        return text
    chunks = chunk_text(text, min(chunk_size, max_chars))
    terms = keywords(query)
    scores = [0] * len(chunks)
    if terms:
        for i, chunk in enumerate(chunks):
            counts = Counter(_WORD_RE.findall(chunk.lower()))
            scores[i] = sum(min(counts.get(t, 0), 3) for t in terms)

    if not terms or max(scores) == 0:
        picked = _even_sample(chunks, max_chars, chunk_size, offset)
        # even sampling may still exceed the budget when chunks vary in size; trim greedily
        chosen, used = [], 0
        for idx in picked:
            if used + len(chunks[idx]) + 2 > max_chars:
                continue
            chosen.append(idx)
            used += len(chunks[idx]) + 2
    else:
        order = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))
        chosen, used = [], 0
        for idx in order:
            if scores[idx] == 0:
                break
            if used + len(chunks[idx]) + 2 > max_chars:
                continue
            chosen.append(idx)
            used += len(chunks[idx]) + 2
        chosen.sort()
    return "\n\n".join(chunks[i] for i in sorted(chosen))[:max_chars]


def neutralize_delimiters(text: str) -> str:
    """Stop user text from closing/opening the prompt's data tags."""
    return _PROMPT_TAG_RE.sub(lambda m: "‹" + m.group(1), text or "")


def normalize_for_match(text: str) -> str:
    """Lower-case and collapse whitespace/punctuation for fuzzy containment checks."""
    return re.sub(r"[\W_]+", " ", (text or "").lower()).strip()


def quote_in_source(quote: str, source: str) -> bool:
    """True if ``quote`` appears in ``source`` (ignoring case, spacing and punctuation)."""
    q = normalize_for_match(quote)
    return bool(q) and q in normalize_for_match(source)


def csv_safe(value: object) -> object:
    """Neutralise spreadsheet formula injection in a CSV cell."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value
