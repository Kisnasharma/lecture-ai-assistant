from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from config import EXPORT_DIR


class ExportError(RuntimeError):
    pass


def export_flashcards_csv(flashcards: list[dict[str, str]], filename: str) -> Path:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = EXPORT_DIR / filename
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question", "answer"])
        writer.writeheader()
        writer.writerows(flashcards)
    return path


def export_flashcards_anki(flashcards: list[dict[str, str]], filename: str) -> Path:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = EXPORT_DIR / filename
    with path.open("w", encoding="utf-8") as handle:
        for card in flashcards:
            question = card.get("question", "").replace("\t", " ")
            answer = card.get("answer", "").replace("\t", " ")
            handle.write(f"{question}\t{answer}\n")
    return path


def export_pdf(title: str, sections: dict[str, Any], filename: str) -> Path:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    except ImportError as exc:
        raise ExportError("Install reportlab to export PDFs.") from exc
    import html

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = EXPORT_DIR / filename
    doc = SimpleDocTemplate(str(path), pagesize=A4, title=title)
    styles = getSampleStyleSheet()
    story = [Paragraph(html.escape(title), styles["Title"]), Spacer(1, 12)]
    for heading, content in sections.items():
        heading_text = html.escape(str(heading).replace("_", " ").title())
        story.append(Paragraph(heading_text, styles["Heading2"]))
        for line in _flatten(content):
            line_text = html.escape(str(line))
            story.append(Paragraph(line_text, styles["BodyText"]))
            story.append(Spacer(1, 6))
    doc.build(story)
    return path


def _flatten(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [f"{key}: {item}" for key, inner in value.items() for item in _flatten(inner)]
    if isinstance(value, list):
        return [item for entry in value for item in _flatten(entry)]
    return [str(value)]
