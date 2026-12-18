"""Central configuration. Values come from environment variables (prefix RA_) or a .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RA_", env_file=PROJECT_ROOT / ".env", extra="ignore"
    )

    # Ollama
    ollama_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3.5:4b"
    embed_model: str = "bge-m3"
    llm_num_ctx: int = 8192
    llm_temperature: float = 0.2
    llm_think: bool = False
    request_timeout: float = 300.0
    embed_batch_size: int = 16

    # Paths (relative paths are resolved against the project root)
    data_dir: Path = Path("data")
    storage_dir: Path = Path("storage")

    # Chunking
    chunk_size: int = 1000  # characters
    chunk_overlap: int = 150

    # Retrieval
    top_k: int = 6
    vector_candidates: int = 30
    keyword_candidates: int = 30
    rrf_k: int = 60
    max_error_code_hits: int = 5
    # Max characters of retrieved text sent to the LLM (~4 chars/token). Keep well under num_ctx.
    max_context_chars: int = 14000
    condense_followups: bool = True
    history_turns: int = 4

    # Server
    host: str = "127.0.0.1"
    port: int = 8000

    def resolve(self, p: Path) -> Path:
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    @property
    def data_path(self) -> Path:
        return self.resolve(self.data_dir)

    @property
    def storage_path(self) -> Path:
        path = self.resolve(self.storage_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def knowledge_db(self) -> Path:
        return self.storage_path / "knowledge.db"

    @property
    def feedback_db(self) -> Path:
        return self.storage_path / "feedback.db"


@lru_cache
def get_settings() -> Settings:
    return Settings()
