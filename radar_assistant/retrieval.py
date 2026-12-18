"""Hybrid retrieval: dense vectors + BM25 keywords fused with Reciprocal Rank Fusion,
plus exact error-code lookup against the structured error-code table."""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import Settings
from .llm import Embedder
from .store import KnowledgeStore, StoredChunk


@dataclass
class Source:
    n: int  # citation number shown to the model and the user
    kind: str  # "chunk" | "error_code"
    doc_path: str
    title: str
    text: str
    page: int | None = None
    heading: str | None = None
    equipment: str = "general"
    category: str = ""
    score: float = 0.0
    chunk_id: str | None = None

    def label(self) -> str:
        loc = self.doc_path
        if self.page:
            loc += f", p. {self.page}"
        if self.heading:
            loc += f" - {self.heading}"
        return loc

    def to_dict(self) -> dict:
        return {
            "n": self.n, "kind": self.kind, "doc_path": self.doc_path, "title": self.title,
            "page": self.page, "heading": self.heading, "equipment": self.equipment,
            "category": self.category, "score": round(self.score, 4), "chunk_id": self.chunk_id,
            "label": self.label(), "text": self.text,
        }


@dataclass
class RetrievalResult:
    query: str
    sources: list[Source] = field(default_factory=list)
    error_code_hits: int = 0


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def _error_code_text(ec: dict) -> str:
    parts = [f"Error code: {ec['code']}"]
    for key, label in (("title", "Title"), ("description", "Description"),
                       ("severity", "Severity"), ("subsystem", "Subsystem"),
                       ("causes", "Possible causes"), ("actions", "Corrective actions")):
        if ec.get(key):
            parts.append(f"{label}: {ec[key]}")
    for k, v in (ec.get("extra") or {}).items():
        parts.append(f"{k}: {v}")
    return "\n".join(parts)


class Retriever:
    def __init__(self, store: KnowledgeStore, embedder: Embedder, settings: Settings):
        self.store = store
        self.embedder = embedder
        self.s = settings

    def retrieve(
        self, query: str, equipment: str | None = None, top_k: int | None = None,
        categories: list[str] | None = None, max_context_chars: int | None = None,
    ) -> RetrievalResult:
        top_k = top_k or self.s.top_k
        result = RetrievalResult(query=query)

        # 1) exact error-code matches go first: they are the most reliable evidence
        codes = self.store.lookup_error_codes(query, equipment, self.s.max_error_code_hits)
        for ec in codes:
            result.sources.append(Source(
                n=len(result.sources) + 1, kind="error_code", doc_path=ec["doc_path"],
                title=f"Error code {ec['code']}", text=_error_code_text(ec),
                equipment=ec["equipment"], category="error_codes", score=1.0,
                heading=f"Error code {ec['code']}",
            ))
        result.error_code_hits = len(codes)

        # 2) hybrid search over all chunks
        qvec = self.embedder.embed([query])
        dense = self.store.vector_search(qvec[0], self.s.vector_candidates, equipment, categories) \
            if qvec.size else []
        sparse = self.store.keyword_search(query, self.s.keyword_candidates, equipment, categories)
        fused = rrf_fuse([[i for i, _ in dense], [i for i, _ in sparse]], self.s.rrf_k)

        chunk_map: dict[str, StoredChunk] = self.store.get_chunks([i for i, _ in fused[: top_k * 2]])
        seen_texts = {s.text for s in result.sources}
        budget = max_context_chars or 10**9
        used = sum(len(s.text) for s in result.sources)
        added = 0
        for cid, score in fused:
            if added >= top_k:
                break
            c = chunk_map.get(cid)
            if c is None:
                continue
            # skip the chunk duplicating an error-code record we already surfaced
            if c.category == "error_codes" and any(c.text.strip() == t.strip() for t in seen_texts):
                continue
            if used + len(c.text) > budget and added > 0:
                break
            result.sources.append(Source(
                n=len(result.sources) + 1, kind="chunk", doc_path=c.doc_path, title=c.title,
                text=c.text, page=c.page, heading=c.heading, equipment=c.equipment,
                category=c.category, score=score, chunk_id=c.id,
            ))
            used += len(c.text)
            added += 1
        return result
