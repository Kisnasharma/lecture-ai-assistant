from __future__ import annotations

import logging
from pathlib import Path

from config import settings

logger = logging.getLogger(__name__)


class TranscriptionError(RuntimeError):
    pass


class WhisperTranscriber:
    """Thin wrapper around local OpenAI Whisper with explicit error messages."""

    def __init__(self, model_name: str = settings.whisper_model) -> None:
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                import whisper
            except ImportError as exc:
                raise TranscriptionError(
                    "Install openai-whisper to transcribe uploaded audio/video files."
                ) from exc
            logger.info("Loading Whisper model: %s", self.model_name)
            self._model = whisper.load_model(self.model_name)
        return self._model

    def transcribe(self, media_path: Path, language: str | None = None) -> str:
        if not media_path.exists():
            raise TranscriptionError(f"Media file not found: {media_path}")
        model = self._load_model()
        options = {"fp16": False}
        if language and language != "auto":
            options["language"] = language
        result = model.transcribe(str(media_path), **options)
        text = (result.get("text") or "").strip()
        if not text:
            raise TranscriptionError("Whisper returned an empty transcript.")
        return text
