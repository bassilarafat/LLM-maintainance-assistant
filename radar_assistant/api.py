"""FastAPI server: chat (SSE streaming), indexing, error-code lookup, feedback, and the web UI."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .assistant import Assistant, Turn
from .config import get_settings

log = logging.getLogger(__name__)
WEB_DIR = Path(__file__).parent / "web"

settings = get_settings()
app = FastAPI(title="Radar Maintenance Assistant", version=__version__)
assistant = Assistant(settings)


# ---------------------------------------------------------------- models
class ChatTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    history: list[ChatTurn] = []
    equipment: str | None = None


class FeedbackRequest(BaseModel):
    interaction_id: int
    rating: int = Field(ge=-1, le=1)  # -1 bad, 0 neutral, 1 good
    comment: str = ""


class IngestRequest(BaseModel):
    rebuild: bool = False


# ---------------------------------------------------------------- ingest job state
class IngestJob:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.log: list[str] = []
        self.report: dict | None = None
        self.started_at: float | None = None
        self.finished_at: float | None = None

    def snapshot(self) -> dict:
        return {"running": self.running, "log": self.log[-200:], "report": self.report,
                "started_at": self.started_at, "finished_at": self.finished_at}


job = IngestJob()


def _run_ingest(rebuild: bool) -> None:
    try:
        rep = assistant.reindex(rebuild=rebuild, progress=job.log.append)
        job.report = rep.__dict__
    except Exception as exc:  # noqa: BLE001
        log.exception("Ingest failed")
        job.log.append(f"Ingest failed: {exc}")
        job.report = {"error": str(exc)}
    finally:
        job.finished_at = time.time()
        job.running = False


# ---------------------------------------------------------------- routes
@app.get("/api/health")
def health():
    return {"version": __version__, **assistant.llm.health(), "index": assistant.store.stats()}


@app.get("/api/equipment")
def equipment():
    return assistant.store.equipment_list()


@app.get("/api/documents")
def documents():
    return assistant.store.list_documents()


@app.post("/api/chat")
def chat(req: ChatRequest):
    history = [Turn(t.role, t.content) for t in req.history]

    def events():
        try:
            for ev in assistant.answer_stream(req.message, history, req.equipment):
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except Exception as exc:  # noqa: BLE001
            log.exception("Chat failed")
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/search")
def search(q: str, equipment: str | None = None, k: int = 8):
    """Retrieval only (no LLM) - handy for debugging what the model will see."""
    res = assistant.retriever.retrieve(q, equipment=equipment, top_k=k)
    return {"query": q, "sources": [s.to_dict() for s in res.sources]}


@app.get("/api/error-codes/{code}")
def error_code(code: str, equipment: str | None = None):
    hits = assistant.store.lookup_error_codes(code, equipment, limit=20)
    if not hits:
        raise HTTPException(404, f"Error code '{code}' not found in the indexed tables")
    return hits


@app.post("/api/ingest")
def start_ingest(req: IngestRequest):
    with job.lock:
        if job.running:
            raise HTTPException(409, "Indexing already running")
        job.running, job.log, job.report = True, [], None
        job.started_at, job.finished_at = time.time(), None
    threading.Thread(target=_run_ingest, args=(req.rebuild,), daemon=True).start()
    return job.snapshot()


@app.get("/api/ingest")
def ingest_status():
    return job.snapshot()


@app.post("/api/feedback")
def feedback(req: FeedbackRequest):
    if not assistant.feedback.rate(req.interaction_id, req.rating, req.comment):
        raise HTTPException(404, "Unknown interaction")
    return {"ok": True}


@app.get("/api/feedback")
def recent_feedback(limit: int = 50):
    return assistant.feedback.recent(limit)


@app.get("/api/files/{path:path}")
def source_file(path: str):
    """Serve an original document (e.g. open a PDF at the cited page: /api/files/x.pdf#page=12)."""
    data_dir = settings.data_path.resolve()
    target = (data_dir / path).resolve()
    if not target.is_relative_to(data_dir) or not target.is_file():
        raise HTTPException(404, "File not found")
    return FileResponse(target, content_disposition_type="inline")


app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
