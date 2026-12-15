"""Document loading and validation.

Supports PDF, DOCX, TXT and MD. Every loader returns the same shape --
a list of ``{"page": int, "text": str}`` -- so the rest of the pipeline is
format-agnostic and page numbers survive into citations.

Validation is deliberately strict and fails with a readable message rather
than an exception trace: malformed uploads are an expected condition in an
enterprise tool, not a bug.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .config import SETTINGS


class IngestError(Exception):
    """Raised for any user-correctable problem with an uploaded file."""


def _clean(text: str) -> str:
    """Normalise whitespace without destroying paragraph structure."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace(" ", " ")          # non-breaking space
    text = re.sub(r"[ \t]+", " ", text)          # collapse runs of spaces
    text = re.sub(r" *\n *", "\n", text)         # trim around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)       # cap blank-line runs
    return text.strip()


def _load_pdf(path: Path) -> List[Dict[str, Any]]:
    try:
        import pdfplumber
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise IngestError("pdfplumber is required to read PDF files") from exc

    pages: List[Dict[str, Any]] = []
    try:
        with pdfplumber.open(str(path)) as pdf:
            if not pdf.pages:
                raise IngestError("PDF '{0}' contains no pages".format(path.name))
            for i, page in enumerate(pdf.pages, start=1):
                text = _clean(page.extract_text() or "")
                if text:
                    pages.append({"page": i, "text": text})
    except IngestError:
        raise
    except Exception as exc:
        raise IngestError("Could not read PDF '{0}': {1}".format(path.name, exc)) from exc

    if not pages:
        raise IngestError(
            "No extractable text in '{0}'. It may be a scanned image; OCR is not enabled.".format(path.name)
        )
    return pages


def _load_docx(path: Path) -> List[Dict[str, Any]]:
    try:
        import docx  # python-docx
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise IngestError("python-docx is required to read DOCX files") from exc

    try:
        document = docx.Document(str(path))
    except Exception as exc:
        raise IngestError("Could not read DOCX '{0}': {1}".format(path.name, exc)) from exc

    parts: List[str] = []
    for para in document.paragraphs:
        if para.text and para.text.strip():
            # Word heading styles are a free structural signal: keep them on
            # their own line so the chunker's heading detector sees them.
            parts.append(para.text.strip())
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    text = _clean("\n\n".join(parts))
    if not text:
        raise IngestError("DOCX '{0}' contains no readable text".format(path.name))
    # DOCX has no reliable page concept without rendering; treat as one page.
    return [{"page": 1, "text": text}]


def _load_text(path: Path) -> List[Dict[str, Any]]:
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            raw = path.read_text(encoding="latin-1")
        except Exception as exc:
            raise IngestError("Could not decode '{0}' as text".format(path.name)) from exc
    except Exception as exc:
        raise IngestError("Could not read '{0}': {1}".format(path.name, exc)) from exc

    text = _clean(raw)
    if not text:
        raise IngestError("'{0}' is empty".format(path.name))
    return [{"page": 1, "text": text}]


_LOADERS = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_text,
    ".md": _load_text,
}


def validate(path: Path) -> Tuple[Path, str]:
    """Check extension, existence and size. Returns (path, extension)."""
    path = Path(path)
    if not path.exists():
        raise IngestError("File not found: {0}".format(path))

    ext = path.suffix.lower()
    if ext not in SETTINGS.allowed_extensions:
        raise IngestError(
            "Unsupported file type '{0}'. Allowed: {1}".format(
                ext or "(none)", ", ".join(SETTINGS.allowed_extensions)
            )
        )

    size_mb = os.path.getsize(str(path)) / (1024 * 1024)
    if size_mb == 0:
        raise IngestError("'{0}' is empty (0 bytes)".format(path.name))
    if size_mb > SETTINGS.max_upload_mb:
        raise IngestError(
            "'{0}' is {1:.1f} MB, over the {2} MB limit".format(path.name, size_mb, SETTINGS.max_upload_mb)
        )
    return path, ext


def load_document(path: Path) -> List[Dict[str, Any]]:
    """Validate and parse a file into ``[{"page": int, "text": str}]``."""
    path, ext = validate(Path(path))
    return _LOADERS[ext](path)
