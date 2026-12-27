"""Structure-aware chunking: split on headings first, then pack sentences up to a size limit.

Chunks never straddle a heading (so a chunk is about one thing) and each keeps its document, heading and ACL
as metadata. One sentence of overlap carries context across chunk boundaries inside a section.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..core.text import sentences

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.M)


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    acl: tuple[str, ...] = ("all",)


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    heading: str
    text: str
    acl: tuple[str, ...] = ("all",)
    meta: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def index_text(self) -> str:
        """What retrieval sees: the body plus its title and heading (cheap, effective context)."""
        return f"{self.title} {self.heading} {self.text}"


def _sections(text: str) -> list[tuple[str, str]]:
    matches = list(_HEADING.finditer(text))
    if not matches:
        return [("", text)]
    out = []
    if text[: matches[0].start()].strip():
        out.append(("", text[: matches[0].start()]))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        out.append((m.group(2).strip(), text[m.end() : end]))
    return out


def chunk_document(doc: Document, max_chars: int = 450, overlap_sentences: int = 1) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading, body in _sections(doc.text):
        sents = sentences(body)
        buf: list[str] = []
        size = 0
        fresh = 0  # sentences in buf that are new (not carried-over overlap)

        def flush() -> None:
            nonlocal buf, size, fresh
            if fresh:
                cid = f"{doc.id}#{len(chunks)}"
                chunks.append(Chunk(cid, doc.id, doc.title, heading, " ".join(buf), doc.acl))
            carry = buf[-overlap_sentences:] if (overlap_sentences and fresh) else []
            buf, size, fresh = list(carry), sum(len(c) + 1 for c in carry), 0

        for s in sents:
            if buf and size + len(s) + 1 > max_chars and fresh:
                flush()
            buf.append(s)
            size += len(s) + 1
            fresh += 1
        if fresh:
            flush()
    return chunks
