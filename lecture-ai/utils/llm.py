from __future__ import annotations

import json
import logging
import re
from typing import Any

from config import settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self) -> None:
        self.provider = settings.llm_provider

    def generate_text(self, prompt: str, *, temperature: float = 0.2) -> str:
        if self.provider == "gemini":
            return self._gemini(prompt, temperature)
        return self._openai_compatible(prompt, temperature)

    def generate_json(self, prompt: str, *, temperature: float = 0.2) -> dict[str, Any]:
        text = self.generate_text(prompt, temperature=temperature)
        return parse_json_response(text)

    def _gemini(self, prompt: str, temperature: float) -> str:
        if not settings.gemini_api_key:
            raise LLMError("Set GEMINI_API_KEY or switch LLM_PROVIDER to openai.")
        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise LLMError("Install google-generativeai to use Gemini.") from exc
        genai.configure(api_key=settings.gemini_api_key)
        model = genai.GenerativeModel(settings.gemini_model)
        response = model.generate_content(
            prompt,
            generation_config={"temperature": temperature, "response_mime_type": "application/json"}
            if "JSON" in prompt[:500].upper()
            else {"temperature": temperature},
        )
        return (response.text or "").strip()

    def _openai_compatible(self, prompt: str, temperature: float) -> str:
        if not settings.openai_api_key:
            raise LLMError("Set OPENAI_API_KEY for OpenAI-compatible generation.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMError("Install openai to use OpenAI-compatible generation.") from exc
        client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)
        response = client.chat.completions.create(
            model=settings.openai_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return response.choices[0].message.content or ""


def extract_first_json_block(text: str) -> str:
    # Find the first opening brace or bracket
    first_brace = text.find("{")
    first_bracket = text.find("[")
    
    if first_brace == -1 and first_bracket == -1:
        return text
        
    if first_brace != -1 and (first_bracket == -1 or first_brace < first_bracket):
        start_char = "{"
        end_char = "}"
        start_idx = first_brace
    else:
        start_char = "["
        end_char = "]"
        start_idx = first_bracket
        
    depth = 0
    in_string = False
    escape = False
    
    for i in range(start_idx, len(text)):
        char = text[i]
        
        if escape:
            escape = False
            continue
            
        if char == "\\":
            escape = True
            continue
            
        if char == '"':
            in_string = not in_string
            continue
            
        if not in_string:
            if char == start_char:
                depth += 1
            elif char == end_char:
                depth -= 1
                if depth == 0:
                    return text[start_idx:i + 1]
                    
    # Fallback to rfind if depth counting didn't close cleanly
    end_idx = text.rfind(end_char)
    if end_idx > start_idx:
        return text[start_idx:end_idx + 1]
    return text[start_idx:]


def parse_json_response(text: str) -> dict[str, Any]:
    text = text.strip()
    
    # Remove markdown code block wrappers if present
    if text.startswith("```"):
        first_newline = text.find("\n")
        if first_newline != -1:
            text = text[first_newline:].strip()
        if text.endswith("```"):
            text = text[:-3].strip()
            
    # Try parsing directly
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Extract the first valid JSON block (dictionary or list)
    text = extract_first_json_block(text)

    # Try parsing again after block extraction
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strip line-level comments and trailing commas to heal the JSON string
    lines = []
    for line in text.splitlines():
        # Remove lines that are purely comments
        stripped = line.strip()
        if stripped.startswith("//") or stripped.startswith("#"):
            continue
        # Remove trailing comments separated by whitespace
        line = re.sub(r"\s+//.*$", "", line)
        line = re.sub(r"\s+#.*$", "", line)
        lines.append(line)
    text = "\n".join(lines)

    # Clean up trailing commas: e.g. ,} -> } or ,] -> ]
    text = re.sub(r",\s*([\}\u005d])", r"\1", text)

    # Try parsing one last time
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        logger.error("Failed to parse JSON response from LLM. Raw text: %s", text)
        raise LLMError(f"The model did not return valid JSON: {exc}") from exc
