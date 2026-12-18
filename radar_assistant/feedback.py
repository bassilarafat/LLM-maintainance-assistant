"""Interaction log + engineer feedback (thumbs up/down, comments). Stored locally in SQLite.
Useful for auditing answers and for building an evaluation set from real questions."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS interactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, question TEXT, search_query TEXT,
    equipment TEXT, answer TEXT, sources TEXT, latency_s REAL, model TEXT,
    rating INTEGER, comment TEXT
);
"""


class FeedbackStore:
    def __init__(self, db_path: Path):
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.executescript(SCHEMA)

    def log(self, question: str, search_query: str, equipment: str | None, answer: str,
            sources: list[dict], latency_s: float, model: str) -> int:
        slim = [{k: s.get(k) for k in ("n", "kind", "doc_path", "page", "chunk_id")} for s in sources]
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO interactions (ts, question, search_query, equipment, answer, sources, "
                "latency_s, model) VALUES (?,?,?,?,?,?,?,?)",
                (time.time(), question, search_query, equipment, answer, json.dumps(slim),
                 latency_s, model),
            )
            return int(cur.lastrowid)

    def rate(self, interaction_id: int, rating: int, comment: str = "") -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE interactions SET rating=?, comment=? WHERE id=?",
                (rating, comment, interaction_id),
            )
            return cur.rowcount > 0

    def recent(self, limit: int = 50) -> list[dict]:
        cur = self._conn.execute(
            "SELECT id, ts, question, equipment, rating, comment, latency_s FROM interactions "
            "ORDER BY id DESC LIMIT ?", (limit,))
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur]

    def export(self) -> list[dict]:
        cur = self._conn.execute("SELECT * FROM interactions ORDER BY id")
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur]
