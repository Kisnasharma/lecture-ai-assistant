from __future__ import annotations

from typing import Any

from utils.llm import LLMClient


class StudyArtifactGenerator:
    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or LLMClient()

    def generate_notes(self, transcript: str) -> dict[str, Any]:
        return self.llm.generate_json(
            f"""
Return strict JSON for structured lecture notes. Ensure all double quotes inside string values are escaped as \\" (e.g. \\"quote\\"). Do not include any other markdown text or conversational replies, only the raw JSON.
Schema:
{{
  "executive_summary": ["..."],
  "key_concepts": [{{"concept": "...", "explanation": "..."}}],
  "important_definitions": [{{"term": "...", "definition": "..."}}],
  "formulas": [{{"name": "...", "formula": "...", "meaning": "..."}}],
  "exam_oriented_notes": ["..."],
  "revision_notes": ["..."],
  "action_items": ["..."],
  "language_notes": "Mention if Hindi/English translation would help."
}}
Lecture transcript:
{transcript[:18000]}
""",
        )

    def generate_quiz(self, transcript: str) -> dict[str, Any]:
        return self.llm.generate_json(
            f"""
Return strict JSON for an exam quiz from the lecture only. Ensure all double quotes inside string values are escaped as \\" (e.g. \\"quote\\"). Do not include any other markdown text or conversational replies, only the raw JSON.
Schema:
{{
  "mcq": [{{"difficulty": "Easy|Medium|Hard", "question": "...", "options": ["A","B","C","D"], "answer": "...", "explanation": "..."}}],
  "true_false": [{{"difficulty": "Easy|Medium|Hard", "question": "...", "answer": true, "explanation": "..."}}],
  "short_answer": [{{"difficulty": "Easy|Medium|Hard", "question": "...", "answer": "..."}}],
  "answer_key": ["..."]
}}
Create at least 6 MCQs, 4 true/false, and 4 short-answer questions.
Transcript:
{transcript[:18000]}
""",
        )

    def generate_flashcards(self, transcript: str) -> list[dict[str, str]]:
        data = self.llm.generate_json(
            f"""
Return strict JSON with a "flashcards" array. Each item must have "question" and "answer". Ensure all double quotes inside string values are escaped as \\" (e.g. \\"quote\\"). Do not include any other markdown text or conversational replies, only the raw JSON.
Create concise flashcards that cover definitions, formulas, examples, and exam facts.
Transcript:
{transcript[:16000]}
"""
        )
        return data.get("flashcards", [])

    def generate_mind_map(self, transcript: str) -> dict[str, Any]:
        return self.llm.generate_json(
            f"""
Return strict JSON for a hierarchical mind map. Ensure all double quotes inside string values are escaped as \\" (e.g. \\"quote\\"). Do not include any other markdown text or conversational replies, only the raw JSON.
Schema:
{{"topic": "Lecture", "children": [{{"topic": "...", "children": [{{"topic": "...", "children": []}}]}}]}}
Transcript:
{transcript[:16000]}
"""
        )
