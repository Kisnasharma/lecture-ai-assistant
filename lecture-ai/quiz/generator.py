from __future__ import annotations

from typing import Any

from utils.generation import StudyArtifactGenerator


class QuizGenerator:
    def __init__(self, generator: StudyArtifactGenerator | None = None) -> None:
        self.generator = generator or StudyArtifactGenerator()

    def generate(self, transcript: str) -> dict[str, Any]:
        return self.generator.generate_quiz(transcript)
