"""Split sections into overlapping chunks, preferring paragraph > line > sentence > word boundaries.
Chunks never cross page/section boundaries, so every chunk has an exact citation location."""

from __future__ import annotations

import hashlib
import re

from .models import Chunk, LoadedDocument

_SEPARATORS = ["\n\n", "\n", r"(?<=[.!?;:])\s+", " "]


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    if not seps:  # hard cut
        return [text[i : i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    pieces = [p for p in re.split(sep, text) if p.strip()]
    if len(pieces) <= 1:
        return _split(text, size, rest)
    out: list[str] = []
    for p in pieces:
        out.extend(_split(p, size, rest) if len(p) > size else [p])
    return out


def split_text(text: str, size: int, overlap: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    pieces = _split(text, size, _SEPARATORS)
    chunks: list[str] = []
    cur = ""
    for p in pieces:
        candidate = f"{cur}\n{p}" if cur else p
        if len(candidate) <= size:
            cur = candidate
            continue
        if cur:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap > 0 else ""
            # start the overlap on a word boundary
            if tail and " " in tail:
                tail = tail[tail.index(" ") + 1 :]
            cur = f"{tail}\n{p}" if tail and len(tail) + len(p) + 1 <= size else p
        else:
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


def chunk_document(doc: LoadedDocument, size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for s_idx, section in enumerate(doc.sections):
        texts = [section.text] if section.atomic else split_text(section.text, size, overlap)
        for c_idx, t in enumerate(texts):
            cid = hashlib.sha1(f"{doc.path}|{s_idx}|{c_idx}|{t}".encode()).hexdigest()[:16]
            chunks.append(
                Chunk(
                    id=cid,
                    doc_path=doc.path,
                    text=t,
                    page=section.page,
                    heading=section.heading,
                    category=doc.category,
                    equipment=doc.equipment,
                    title=doc.title,
                )
            )
    return chunks
