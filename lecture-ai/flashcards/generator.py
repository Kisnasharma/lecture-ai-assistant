from __future__ import annotations

from utils.generation import StudyArtifactGenerator


class FlashcardGenerator:
    def __init__(self, generator: StudyArtifactGenerator | None = None) -> None:
        self.generator = generator or StudyArtifactGenerator()

    def generate(self, transcript: str) -> list[dict[str, str]]:
        return self.generator.generate_flashcards(transcript)
