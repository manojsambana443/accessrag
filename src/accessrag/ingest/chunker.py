"""Heading-aware chunking.

1. split the document into sections on markdown headings (or ALL CAPS / numbered headings
   that come out of PDFs), so a chunk never mixes two policies
2. inside a section, pack whole paragraphs up to `size` words
3. a paragraph longer than `size` is split on sentence boundaries, with `overlap` words
   carried over so a fact split across the boundary is still retrievable
Each chunk keeps its section heading, which goes into both the embedding text and the
citation shown to the user.
"""

import re
from dataclasses import dataclass

_HEADING = re.compile(r"^(#{1,6}\s+.+|[A-Z][A-Z0-9 &/,-]{3,60}|\d+(\.\d+)*\.?\s+[A-Z].{2,80})$")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


@dataclass
class TextChunk:
    heading: str | None
    text: str


def _sections(text: str) -> list[tuple[str | None, str]]:
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and len(stripped) < 90 and _HEADING.match(stripped) and not stripped.endswith("."):
            sections.append((stripped.lstrip("#").strip(), []))
        else:
            sections[-1][1].append(line)
    return [(h, "\n".join(body).strip()) for h, body in sections if "\n".join(body).strip()]


def _words(s: str) -> int:
    return len(s.split())


def _split_long(paragraph: str, size: int, overlap: int) -> list[str]:
    sentences = _SENT.split(paragraph)
    out, cur = [], []
    for s in sentences:
        if cur and _words(" ".join(cur + [s])) > size:
            out.append(" ".join(cur))
            tail = " ".join(cur).split()[-overlap:] if overlap else []
            cur = [" ".join(tail)] if tail else []
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    # a single sentence longer than size: hard split on words
    final = []
    for piece in out:
        w = piece.split()
        if len(w) <= size:
            final.append(piece)
            continue
        step = max(size - overlap, 1)
        final.extend(" ".join(w[i : i + size]) for i in range(0, len(w), step))
    return final


def chunk_text(text: str, size: int = 180, overlap: int = 30) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    for heading, body in _sections(text):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        buf: list[str] = []
        for p in paragraphs:
            if _words(p) > size:
                if buf:
                    chunks.append(TextChunk(heading, "\n\n".join(buf)))
                    buf = []
                chunks.extend(TextChunk(heading, piece) for piece in _split_long(p, size, overlap))
            elif _words("\n\n".join(buf + [p])) > size:
                chunks.append(TextChunk(heading, "\n\n".join(buf)))
                buf = [p]
            else:
                buf.append(p)
        if buf:
            chunks.append(TextChunk(heading, "\n\n".join(buf)))
    return chunks
