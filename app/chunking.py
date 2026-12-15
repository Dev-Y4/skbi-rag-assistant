"""Structure-aware chunking.

Enterprise policy documents are heading-structured ("4.2 Remote Access").
Splitting on a blind character window destroys that structure and produces
citations a human cannot verify. So we:

  1. detect headings and split the page into sections;
  2. pack whole paragraphs into ~chunk_size windows, never crossing a section
     or page boundary;
  3. carry (filename, page, section) on every chunk, which is what makes the
     citation meaningful and what the ACL filter keys off.

Overlap is applied within a section only, so a sentence split across a window
boundary still appears whole in one of the two chunks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

from .config import SETTINGS

# "3.", "3.1", "3.1.2", "Section 4 -", or an ALL-CAPS / Title-Case short line.
_HEADING_RE = re.compile(
    r"^\s*(?:(?:section\s+)?\d+(?:\.\d+)*\s*[.)\-:]?\s+\S.*"
    r"|[A-Z][A-Z0-9 ,&/()\-]{3,70}"
    r"|[A-Z][\w\- ]{3,60}:)\s*$",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass
class Chunk:
    """One retrievable unit of text plus everything needed to cite it."""

    text: str
    filename: str
    page: int
    section: str
    acl: str
    chunk_index: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        bits = [self.filename]
        if self.page:
            bits.append("p.{0}".format(self.page))
        if self.section and self.section != "Document":
            bits.append(self.section)
        return " | ".join(bits)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "filename": self.filename,
            "page": self.page,
            "section": self.section,
            "acl": self.acl,
            "chunk_index": self.chunk_index,
            "meta": self.meta,
        }


def _looks_like_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return False
    if stripped.endswith("."):           # most sentences do; headings rarely
        return False
    return bool(_HEADING_RE.match(stripped))


def split_sections(text: str) -> List[Dict[str, str]]:
    """Split page text into [{section, body}], preserving order."""
    lines = text.splitlines()
    sections: List[Dict[str, str]] = []
    current_title = "Document"
    buffer: List[str] = []

    for line in lines:
        if _looks_like_heading(line):
            if buffer and "".join(buffer).strip():
                sections.append({"section": current_title, "body": "\n".join(buffer).strip()})
            current_title = line.strip().rstrip(":")
            buffer = []
        else:
            buffer.append(line)

    if buffer and "".join(buffer).strip():
        sections.append({"section": current_title, "body": "\n".join(buffer).strip()})
    if not sections:
        sections = [{"section": "Document", "body": text.strip()}]
    return sections


def _pack(body: str, size: int, overlap: int) -> List[str]:
    """Pack paragraphs into <=size windows with character overlap."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    if not paragraphs:
        return []

    windows: List[str] = []
    current = ""
    for para in paragraphs:
        candidate = (current + "\n\n" + para).strip() if current else para
        if len(candidate) <= size or not current:
            current = candidate
        else:
            windows.append(current)
            tail = current[-overlap:] if overlap else ""
            current = (tail + "\n\n" + para).strip() if tail else para
    if current:
        windows.append(current)

    # A single paragraph longer than `size` still needs hard splitting.
    final: List[str] = []
    for window in windows:
        if len(window) <= size * 1.5:
            final.append(window)
            continue
        step = max(1, size - overlap)
        for i in range(0, len(window), step):
            piece = window[i : i + size].strip()
            if piece:
                final.append(piece)
    return final


def chunk_pages(
    pages: List[Dict[str, Any]],
    *,
    filename: str,
    acl: str,
    size: int = None,
    overlap: int = None,
) -> List[Chunk]:
    """Turn [{page, text}] into citable chunks."""
    size = size or SETTINGS.chunk_size
    overlap = overlap if overlap is not None else SETTINGS.chunk_overlap

    chunks: List[Chunk] = []
    index = 0
    for page in pages:
        page_no = int(page.get("page", 0) or 0)
        for section in split_sections(page.get("text", "") or ""):
            for window in _pack(section["body"], size, overlap):
                chunks.append(
                    Chunk(
                        text=window,
                        filename=filename,
                        page=page_no,
                        section=section["section"],
                        acl=acl,
                        chunk_index=index,
                    )
                )
                index += 1
    return chunks
