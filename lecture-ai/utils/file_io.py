from __future__ import annotations

import re
import shutil
from pathlib import Path

from config import TRANSCRIPT_DIR, UPLOAD_DIR


SAFE_NAME = re.compile(r"[^a-zA-Z0-9._-]+")


def safe_filename(name: str) -> str:
    cleaned = SAFE_NAME.sub("_", name).strip("._")
    return cleaned or "lecture"


def save_uploaded_file(uploaded_file) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_DIR / safe_filename(uploaded_file.name)
    with destination.open("wb") as handle:
        handle.write(uploaded_file.getbuffer())
    return destination


def save_transcript(title: str, transcript: str) -> Path:
    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    destination = TRANSCRIPT_DIR / f"{safe_filename(title)}.txt"
    destination.write_text(transcript, encoding="utf-8")
    return destination


def copy_to_uploads(path: Path) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_DIR / safe_filename(path.name)
    if path.resolve() != destination.resolve():
        shutil.copy2(path, destination)
    return destination
