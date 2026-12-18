"""Knowledge store: one SQLite file holding documents, chunks, an FTS5 (BM25) keyword index,
embeddings (float32 BLOBs, searched in-memory with numpy) and a structured error-code table.

Brute-force cosine search over a few tens of thousands of chunks takes milliseconds, needs no
extra services and keeps the whole knowledge base in a single, easy-to-back-up file."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .ingest.models import Chunk, ErrorCodeRecord

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS documents (
    path TEXT PRIMARY KEY, sha256 TEXT, category TEXT, equipment TEXT, title TEXT,
    n_chunks INTEGER, n_error_codes INTEGER, warnings TEXT, indexed_at REAL
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY, doc_path TEXT, text TEXT, page INTEGER, heading TEXT,
    category TEXT, equipment TEXT, title TEXT, embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_path);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(chunk_id UNINDEXED, body);
CREATE TABLE IF NOT EXISTS error_codes (
    code_norm TEXT, code TEXT, doc_path TEXT, equipment TEXT, title TEXT, description TEXT,
    severity TEXT, subsystem TEXT, causes TEXT, actions TEXT, extra TEXT
);
CREATE INDEX IF NOT EXISTS idx_ec_norm ON error_codes(code_norm);
"""

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_CODE_CANDIDATE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-_./:#]*[A-Za-z0-9]|[A-Za-z0-9]")


def normalize_code(code: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(code).upper())


def code_candidates(text: str) -> set[str]:
    """Normalised tokens in free text that could be error codes (contain a digit, len >= 2).
    Also joins adjacent tokens so 'E 1234' and 'ALM-12 3' style spellings are caught."""
    toks = _CODE_CANDIDATE_RE.findall(text)
    cands: set[str] = set()
    for i, t in enumerate(toks):
        n = normalize_code(t)
        if len(n) >= 2 and any(c.isdigit() for c in n):
            cands.add(n)
        if i + 1 < len(toks):
            j = normalize_code(t + toks[i + 1])
            if len(j) >= 3 and any(c.isdigit() for c in j) and len(t) <= 5:
                cands.add(j)
    return cands


def fts_query(text: str) -> str | None:
    terms = {t.lower() for t in _TOKEN_RE.findall(text) if len(t) > 1 or t.isdigit()}
    if not terms:
        return None
    return " OR ".join(f'"{t}"' for t in sorted(terms))


@dataclass
class StoredChunk:
    id: str
    doc_path: str
    text: str
    page: int | None
    heading: str | None
    category: str
    equipment: str
    title: str

    def to_dict(self) -> dict:
        return asdict(self)


_CHUNK_COLS = "id, doc_path, text, page, heading, category, equipment, title"


class KnowledgeStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)
        self._matrix: np.ndarray | None = None
        self._ids: list[str] = []
        self._meta_rows: list[tuple[str, str]] = []  # (category, equipment) per row
        self._loaded_version: str | None = None

    # ---------------------------------------------------------------- meta
    def get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))

    def _touch(self) -> None:
        """Record that the index changed, so every process (web server, CLI) reloads its
        in-memory embedding matrix on the next search."""
        self.set_meta("index_version", str(time.time_ns()))
        self._matrix = None

    # ---------------------------------------------------------------- documents
    def document_hashes(self) -> dict[str, str]:
        return dict(self._conn.execute("SELECT path, sha256 FROM documents"))

    def list_documents(self) -> list[dict]:
        cur = self._conn.execute(
            "SELECT path, category, equipment, title, n_chunks, n_error_codes, warnings, "
            "indexed_at FROM documents ORDER BY path"
        )
        cols = [c[0] for c in cur.description]
        out = []
        for row in cur:
            d = dict(zip(cols, row))
            d["warnings"] = json.loads(d["warnings"] or "[]")
            out.append(d)
        return out

    def delete_document(self, path: str) -> None:
        with self._lock, self._conn:
            ids = [r[0] for r in self._conn.execute("SELECT id FROM chunks WHERE doc_path=?", (path,))]
            self._conn.executemany("DELETE FROM chunks_fts WHERE chunk_id=?", [(i,) for i in ids])
            self._conn.execute("DELETE FROM chunks WHERE doc_path=?", (path,))
            self._conn.execute("DELETE FROM error_codes WHERE doc_path=?", (path,))
            self._conn.execute("DELETE FROM documents WHERE path=?", (path,))
        self._touch()

    def add_document(
        self,
        path: str,
        sha256: str,
        category: str,
        equipment: str,
        title: str,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        error_codes: Iterable[ErrorCodeRecord] = (),
        warnings: list[str] | None = None,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks / embeddings length mismatch")
        error_codes = list(error_codes)
        self.delete_document(path)
        with self._lock, self._conn:
            self._conn.executemany(
                "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?,?,?)",
                [
                    (c.id, c.doc_path, c.text, c.page, c.heading, c.category, c.equipment,
                     c.title, np.asarray(e, dtype=np.float32).tobytes())
                    for c, e in zip(chunks, embeddings)
                ],
            )
            self._conn.executemany(
                "INSERT INTO chunks_fts (chunk_id, body) VALUES (?, ?)",
                [(c.id, c.index_text()) for c in chunks],
            )
            self._conn.executemany(
                "INSERT INTO error_codes VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (normalize_code(r.code), r.code, path, equipment, r.title, r.description,
                     r.severity, r.subsystem, r.causes, r.actions, json.dumps(r.extra))
                    for r in error_codes
                ],
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?,?,?)",
                (path, sha256, category, equipment, title, len(chunks), len(error_codes),
                 json.dumps(warnings or []), time.time()),
            )
        self._touch()

    def clear(self) -> None:
        with self._lock, self._conn:
            for t in ("chunks", "chunks_fts", "error_codes", "documents"):
                self._conn.execute(f"DELETE FROM {t}")
        self._touch()

    # ---------------------------------------------------------------- reads
    def get_chunks(self, ids: list[str]) -> dict[str, StoredChunk]:
        if not ids:
            return {}
        q = f"SELECT {_CHUNK_COLS} FROM chunks WHERE id IN ({','.join('?' * len(ids))})"
        return {r[0]: StoredChunk(*r) for r in self._conn.execute(q, ids)}

    def chunks_for_document(self, path: str) -> list[StoredChunk]:
        q = f"SELECT {_CHUNK_COLS} FROM chunks WHERE doc_path=? ORDER BY rowid"
        return [StoredChunk(*r) for r in self._conn.execute(q, (path,))]

    def stats(self) -> dict:
        one = lambda q: self._conn.execute(q).fetchone()[0]  # noqa: E731
        return {
            "documents": one("SELECT COUNT(*) FROM documents"),
            "chunks": one("SELECT COUNT(*) FROM chunks"),
            "error_codes": one("SELECT COUNT(*) FROM error_codes"),
            "embed_model": self.get_meta("embed_model"),
            "embed_dim": self.get_meta("embed_dim"),
        }

    def equipment_list(self) -> list[str]:
        return [r[0] for r in self._conn.execute(
            "SELECT DISTINCT equipment FROM documents ORDER BY equipment")]

    # ---------------------------------------------------------------- search
    def _load_matrix(self) -> None:
        with self._lock:
            self._loaded_version = self.get_meta("index_version")
            rows = self._conn.execute(
                "SELECT id, category, equipment, embedding FROM chunks").fetchall()
            self._ids = [r[0] for r in rows]
            self._meta_rows = [(r[1], r[2]) for r in rows]
            if rows:
                self._matrix = np.vstack([np.frombuffer(r[3], dtype=np.float32) for r in rows])
            else:
                self._matrix = np.zeros((0, 0), dtype=np.float32)

    def _mask(self, equipment: str | None, categories: list[str] | None) -> np.ndarray:
        mask = np.ones(len(self._ids), dtype=bool)
        if equipment:
            # "general" documents apply to every equipment
            mask &= np.array([e in (equipment, "general") for _, e in self._meta_rows], dtype=bool)
        if categories:
            mask &= np.array([c in categories for c, _ in self._meta_rows], dtype=bool)
        return mask

    def vector_search(
        self, query_vec: np.ndarray, k: int, equipment: str | None = None,
        categories: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        if self._matrix is None or self.get_meta("index_version") != self._loaded_version:
            self._load_matrix()
        if self._matrix is None or self._matrix.size == 0:
            return []
        scores = self._matrix @ np.asarray(query_vec, dtype=np.float32).ravel()
        mask = self._mask(equipment, categories)
        scores = np.where(mask, scores, -np.inf)
        k = min(k, int(mask.sum()))
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self._ids[i], float(scores[i])) for i in top]

    def keyword_search(
        self, text: str, k: int, equipment: str | None = None,
        categories: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        q = fts_query(text)
        if not q:
            return []
        sql = (
            "SELECT f.chunk_id, bm25(chunks_fts) AS score FROM chunks_fts f "
            "JOIN chunks c ON c.id = f.chunk_id WHERE chunks_fts MATCH ?"
        )
        params: list = [q]
        if equipment:
            sql += " AND c.equipment IN (?, 'general')"
            params.append(equipment)
        if categories:
            sql += f" AND c.category IN ({','.join('?' * len(categories))})"
            params.extend(categories)
        sql += " ORDER BY score LIMIT ?"
        params.append(k)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [(r[0], -float(r[1])) for r in rows]  # bm25(): lower is better

    def lookup_error_codes(self, text: str, equipment: str | None = None, limit: int = 5) -> list[dict]:
        cands = code_candidates(text)
        if not cands:
            return []
        sql = (f"SELECT code, doc_path, equipment, title, description, severity, subsystem, "
               f"causes, actions, extra FROM error_codes WHERE code_norm IN "
               f"({','.join('?' * len(cands))})")
        params: list = list(cands)
        if equipment:
            sql += " AND equipment IN (?, 'general')"
            params.append(equipment)
        sql += " LIMIT ?"
        params.append(limit)
        cur = self._conn.execute(sql, params)
        cols = [c[0] for c in cur.description]
        out = []
        for row in cur:
            d = dict(zip(cols, row))
            d["extra"] = json.loads(d["extra"] or "{}")
            out.append(d)
        return out

    def close(self) -> None:
        self._conn.close()
