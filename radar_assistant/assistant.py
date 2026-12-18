"""RAG orchestration: (condense follow-up) -> retrieve -> prompt -> stream answer -> log."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Iterator

from .config import Settings, get_settings
from .feedback import FeedbackStore
from .ingest.pipeline import IngestReport, ingest
from .llm import OllamaClient
from .prompts import CONDENSE_PROMPT, SYSTEM_PROMPT, build_user_message
from .retrieval import Retriever
from .store import KnowledgeStore

log = logging.getLogger(__name__)

MAX_HISTORY_MSG_CHARS = 1500


@dataclass
class Turn:
    role: str  # "user" | "assistant"
    content: str


class Assistant:
    def __init__(self, settings: Settings | None = None, llm: OllamaClient | None = None,
                 store: KnowledgeStore | None = None, feedback: FeedbackStore | None = None):
        self.s = settings or get_settings()
        self.llm = llm or OllamaClient(self.s)
        self.store = store or KnowledgeStore(self.s.knowledge_db)
        self.feedback = feedback or FeedbackStore(self.s.feedback_db)
        self.retriever = Retriever(self.store, self.llm, self.s)

    # ------------------------------------------------------------- indexing
    def reindex(self, rebuild: bool = False, progress=None) -> IngestReport:
        return ingest(self.store, self.llm, self.s, rebuild=rebuild, progress=progress)

    # ------------------------------------------------------------- helpers
    def _trim_history(self, history: list[Turn]) -> list[Turn]:
        turns = history[-2 * self.s.history_turns :] if self.s.history_turns > 0 else []
        return [Turn(t.role, t.content[:MAX_HISTORY_MSG_CHARS]) for t in turns
                if t.role in ("user", "assistant") and t.content.strip()]

    def condense(self, question: str, history: list[Turn]) -> str:
        if not history or not self.s.condense_followups:
            return question
        convo = "\n".join(f"{t.role.upper()}: {t.content[:600]}" for t in history)
        try:
            q = self.llm.chat(
                [{"role": "user", "content": CONDENSE_PROMPT.format(history=convo, question=question)}],
                temperature=0.0,
            ).strip().strip('"').splitlines()[0].strip()
            return q or question
        except Exception:  # noqa: BLE001 - fall back to the raw question
            log.exception("Query condensation failed")
            return question

    # ------------------------------------------------------------- main entry
    def answer_stream(self, question: str, history: list[Turn] | None = None,
                      equipment: str | None = None) -> Iterator[dict]:
        """Yields events: {"type": "status"|"sources"|"token"|"done"|"error", ...}."""
        t0 = time.time()
        history = self._trim_history(history or [])
        equipment = equipment or None

        yield {"type": "status", "message": "Searching documentation..."}
        search_query = self.condense(question, history)
        retrieval = self.retriever.retrieve(
            search_query, equipment=equipment, max_context_chars=self.s.max_context_chars)
        sources = [s.to_dict() for s in retrieval.sources]
        yield {"type": "sources", "search_query": search_query, "sources": sources}

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += [{"role": t.role, "content": t.content} for t in history]
        messages.append({"role": "user",
                         "content": build_user_message(question, retrieval.sources, equipment)})

        yield {"type": "status", "message": "Generating answer..."}
        parts: list[str] = []
        try:
            for token in self.llm.chat_stream(messages):
                parts.append(token)
                yield {"type": "token", "text": token}
        except Exception as exc:  # noqa: BLE001
            log.exception("Generation failed")
            yield {"type": "error", "message": str(exc)}
            return

        answer = "".join(parts)
        latency = time.time() - t0
        interaction_id = self.feedback.log(
            question, search_query, equipment, answer, sources, latency, self.s.llm_model)
        yield {"type": "done", "interaction_id": interaction_id, "latency_s": round(latency, 2)}

    def answer(self, question: str, history: list[Turn] | None = None,
               equipment: str | None = None) -> dict:
        """Non-streaming convenience wrapper."""
        out = {"answer": "", "sources": [], "search_query": question}
        for ev in self.answer_stream(question, history, equipment):
            if ev["type"] == "token":
                out["answer"] += ev["text"]
            elif ev["type"] == "sources":
                out["sources"] = ev["sources"]
                out["search_query"] = ev["search_query"]
            elif ev["type"] == "done":
                out["interaction_id"] = ev["interaction_id"]
                out["latency_s"] = ev["latency_s"]
            elif ev["type"] == "error":
                raise RuntimeError(ev["message"])
        return out
