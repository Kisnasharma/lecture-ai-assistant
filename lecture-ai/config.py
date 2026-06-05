from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass

DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
TRANSCRIPT_DIR = DATA_DIR / "transcripts"
EXPORT_DIR = DATA_DIR / "exports"
CHROMA_DIR = BASE_DIR / "chroma_store"
DB_PATH = DATA_DIR / "lecture_ai.sqlite3"


@dataclass(frozen=True)
class Settings:
    app_name: str = "Lecture AI"
    llm_provider: str = os.getenv("LLM_PROVIDER", "gemini").lower()
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    openai_base_url: str | None = os.getenv("OPENAI_BASE_URL")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    whisper_model: str = os.getenv("WHISPER_MODEL", "base")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "140"))
    auth_enabled: bool = os.getenv("AUTH_ENABLED", "false").lower() == "true"
    app_password: str | None = os.getenv("APP_PASSWORD")


settings = Settings()


def ensure_directories() -> None:
    for directory in (DATA_DIR, UPLOAD_DIR, TRANSCRIPT_DIR, EXPORT_DIR, CHROMA_DIR):
        directory.mkdir(parents=True, exist_ok=True)
