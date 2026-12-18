"""Thin client for the local Ollama HTTP API (chat + embeddings). Nothing leaves this machine."""

from __future__ import annotations

import json
import logging
from typing import Iterator, Protocol, Sequence

import httpx
import numpy as np

from .config import Settings, get_settings

log = logging.getLogger(__name__)


class OllamaError(RuntimeError):
    pass


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class OllamaClient:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        self._http = httpx.Client(base_url=self.s.ollama_url, timeout=self.s.request_timeout)
        self._think_supported = True

    # ------------------------------------------------------------------ health
    def list_models(self) -> list[str]:
        r = self._http.get("/api/tags")
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]

    def health(self) -> dict:
        try:
            models = self.list_models()
        except Exception as exc:  # noqa: BLE001
            return {"ollama": False, "error": str(exc)}

        def present(name: str) -> bool:
            # "bge-m3" matches "bge-m3:latest"
            return any(m == name or m.split(":")[0] == name for m in models)

        return {
            "ollama": True,
            "llm_model": self.s.llm_model,
            "llm_available": present(self.s.llm_model),
            "embed_model": self.s.embed_model,
            "embed_available": present(self.s.embed_model),
        }

    # -------------------------------------------------------------- embeddings
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return L2-normalised float32 embeddings, shape (n, dim)."""
        out: list[list[float]] = []
        bs = max(1, self.s.embed_batch_size)
        for i in range(0, len(texts), bs):
            batch = list(texts[i : i + bs])
            r = self._http.post("/api/embed", json={"model": self.s.embed_model, "input": batch})
            if r.status_code != 200:
                raise OllamaError(f"Embedding failed ({r.status_code}): {r.text}")
            out.extend(r.json()["embeddings"])
        arr = np.asarray(out, dtype=np.float32)
        if arr.size == 0:
            return arr.reshape(0, 0)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    # -------------------------------------------------------------------- chat
    def _payload(self, messages: list[dict], stream: bool, temperature: float | None) -> dict:
        payload = {
            "model": self.s.llm_model,
            "messages": messages,
            "stream": stream,
            "options": {
                "num_ctx": self.s.llm_num_ctx,
                "temperature": self.s.llm_temperature if temperature is None else temperature,
            },
        }
        if self._think_supported:
            payload["think"] = self.s.llm_think
        return payload

    def _maybe_disable_think(self, status: int, body: str) -> bool:
        """Older/non-thinking models reject the `think` field; retry without it."""
        if self._think_supported and status == 400 and "think" in body.lower():
            log.info("Model does not support 'think' parameter; disabling it.")
            self._think_supported = False
            return True
        return False

    def chat(self, messages: list[dict], temperature: float | None = None) -> str:
        for _ in range(2):
            r = self._http.post("/api/chat", json=self._payload(messages, False, temperature))
            if r.status_code == 200:
                return r.json()["message"]["content"]
            if not self._maybe_disable_think(r.status_code, r.text):
                break
        raise OllamaError(f"Chat failed ({r.status_code}): {r.text}")

    def chat_stream(self, messages: list[dict], temperature: float | None = None) -> Iterator[str]:
        for _ in range(2):
            with self._http.stream(
                "POST", "/api/chat", json=self._payload(messages, True, temperature)
            ) as r:
                if r.status_code != 200:
                    body = r.read().decode(errors="replace")
                    if self._maybe_disable_think(r.status_code, body):
                        continue
                    raise OllamaError(f"Chat failed ({r.status_code}): {body}")
                for line in r.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise OllamaError(data["error"])
                    token = data.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if data.get("done"):
                        return
            return
