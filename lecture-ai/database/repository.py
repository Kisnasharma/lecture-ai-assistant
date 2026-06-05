from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from config import DB_PATH


@dataclass
class Lecture:
    id: int
    title: str
    source_type: str
    source: str
    transcript: str
    notes: dict[str, Any]
    quiz: dict[str, Any]
    flashcards: list[dict[str, str]]
    mind_map: dict[str, Any]
    subject: str
    created_at: str


class LectureRepository:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lectures (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source TEXT NOT NULL,
                    transcript TEXT NOT NULL,
                    notes_json TEXT NOT NULL DEFAULT '{}',
                    quiz_json TEXT NOT NULL DEFAULT '{}',
                    flashcards_json TEXT NOT NULL DEFAULT '[]',
                    mind_map_json TEXT NOT NULL DEFAULT '{}',
                    subject TEXT NOT NULL DEFAULT 'General',
                    created_at TEXT NOT NULL
                )
                """
            )
            # Safe migration for existing DB files
            try:
                conn.execute("ALTER TABLE lectures ADD COLUMN subject TEXT NOT NULL DEFAULT 'General'")
            except sqlite3.OperationalError:
                pass

    def create_lecture(self, title: str, source_type: str, source: str, transcript: str, subject: str = "General") -> int:
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO lectures
                (title, source_type, source, transcript, subject, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    title,
                    source_type,
                    source,
                    transcript,
                    subject,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            return int(cursor.lastrowid)

    def update_artifacts(
        self,
        lecture_id: int,
        *,
        notes: dict[str, Any] | None = None,
        quiz: dict[str, Any] | None = None,
        flashcards: list[dict[str, str]] | None = None,
        mind_map: dict[str, Any] | None = None,
    ) -> None:
        fields: list[str] = []
        values: list[str | int] = []
        if notes is not None:
            fields.append("notes_json = ?")
            values.append(json.dumps(notes, ensure_ascii=False))
        if quiz is not None:
            fields.append("quiz_json = ?")
            values.append(json.dumps(quiz, ensure_ascii=False))
        if flashcards is not None:
            fields.append("flashcards_json = ?")
            values.append(json.dumps(flashcards, ensure_ascii=False))
        if mind_map is not None:
            fields.append("mind_map_json = ?")
            values.append(json.dumps(mind_map, ensure_ascii=False))
        if not fields:
            return
        values.append(lecture_id)
        with self.connect() as conn:
            conn.execute(f"UPDATE lectures SET {', '.join(fields)} WHERE id = ?", values)

    def delete_lecture(self, lecture_id: int) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM lectures WHERE id = ?", (lecture_id,))

    def rename_lecture(self, lecture_id: int, new_title: str) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE lectures SET title = ? WHERE id = ?", (new_title, lecture_id))

    def rename_subject(self, old_subject: str, new_subject: str) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE lectures SET subject = ? WHERE subject = ?", (new_subject, old_subject))

    def list_lectures(self) -> list[Lecture]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM lectures ORDER BY created_at DESC").fetchall()
        return [self._row_to_lecture(row) for row in rows]

    def get_lecture(self, lecture_id: int) -> Lecture | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM lectures WHERE id = ?", (lecture_id,)).fetchone()
        return self._row_to_lecture(row) if row else None

    def _row_to_lecture(self, row: sqlite3.Row) -> Lecture:
        return Lecture(
            id=int(row["id"]),
            title=row["title"],
            source_type=row["source_type"],
            source=row["source"],
            transcript=row["transcript"],
            notes=json.loads(row["notes_json"] or "{}"),
            quiz=json.loads(row["quiz_json"] or "{}"),
            flashcards=json.loads(row["flashcards_json"] or "[]"),
            mind_map=json.loads(row["mind_map_json"] or "{}"),
            subject=row["subject"] if "subject" in row.keys() else "General",
            created_at=row["created_at"],
        )
