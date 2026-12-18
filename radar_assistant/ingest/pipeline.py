"""Incremental indexing of the data directory into the knowledge store."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..config import Settings
from ..llm import Embedder
from ..store import KnowledgeStore
from .chunking import chunk_document
from .loaders import SUPPORTED_EXT, load_file

log = logging.getLogger(__name__)

# Files inside the data dir that are documentation for humans, not knowledge.
IGNORED_NAMES = {"readme.md", "readme.txt"}


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    warnings: dict[str, list[str]] = field(default_factory=dict)
    chunks_written: int = 0

    def summary(self) -> str:
        return (f"added={len(self.added)} updated={len(self.updated)} removed={len(self.removed)} "
                f"unchanged={len(self.unchanged)} failed={len(self.failed)} "
                f"chunks_written={self.chunks_written}")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def discover_files(data_dir: Path) -> list[Path]:
    if not data_dir.exists():
        return []
    return sorted(
        p for p in data_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXT
        and p.name.lower() not in IGNORED_NAMES
        and not p.name.startswith(("~$", "."))
        and ".template." not in p.name.lower()
    )


def ingest(
    store: KnowledgeStore,
    embedder: Embedder,
    settings: Settings,
    rebuild: bool = False,
    progress: Callable[[str], None] | None = None,
) -> IngestReport:
    say = progress or (lambda m: log.info(m))
    report = IngestReport()
    data_dir = settings.data_path

    # Changing the embedding model invalidates every stored vector.
    prev_model = store.get_meta("embed_model")
    if prev_model and prev_model != settings.embed_model:
        say(f"Embedding model changed ({prev_model} -> {settings.embed_model}); full rebuild.")
        rebuild = True
    if rebuild:
        store.clear()

    known = store.document_hashes()
    files = discover_files(data_dir)
    seen: set[str] = set()

    for i, path in enumerate(files, start=1):
        rel = path.relative_to(data_dir).as_posix()
        seen.add(rel)
        try:
            digest = file_sha256(path)
            if known.get(rel) == digest:
                report.unchanged.append(rel)
                continue
            say(f"[{i}/{len(files)}] Indexing {rel}")
            doc = load_file(path, data_dir)
            chunks = chunk_document(doc, settings.chunk_size, settings.chunk_overlap)
            vectors = embedder.embed([c.index_text() for c in chunks]) if chunks else []
            if chunks:
                store.set_meta("embed_model", settings.embed_model)
                store.set_meta("embed_dim", str(vectors.shape[1]))
            store.add_document(
                path=rel, sha256=digest, category=doc.category, equipment=doc.equipment,
                title=doc.title, chunks=chunks, embeddings=vectors,
                error_codes=doc.error_codes, warnings=doc.warnings,
            )
            report.chunks_written += len(chunks)
            (report.updated if rel in known else report.added).append(rel)
            if doc.warnings:
                report.warnings[rel] = doc.warnings
                for w in doc.warnings:
                    say(f"  warning: {w}")
        except Exception as exc:  # noqa: BLE001 - keep going, report per file
            log.exception("Failed to ingest %s", rel)
            report.failed[rel] = f"{type(exc).__name__}: {exc}"
            say(f"  FAILED: {exc}")

    for rel in set(known) - seen:
        store.delete_document(rel)
        report.removed.append(rel)
        say(f"Removed {rel} (file no longer present)")

    say(report.summary())
    return report
