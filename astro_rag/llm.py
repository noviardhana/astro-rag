"""Thin Gemini wrapper shared by the RAG generator and the evaluation judge."""
from __future__ import annotations

import logging
import json
import re
import time
from typing import Iterator

from . import config as cfg

log = logging.getLogger(__name__)

RETRY_CODES = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """Raised when the Gemini call fails after all retries."""


def generate_text(
    prompt: str,
    model_name: str = cfg.GEMINI_MODEL,
    system_instruction: str | None = None,
    temperature: float = 0.15,
    json_output: bool = False,
    max_retries: int = 3,
) -> str:
    """Call Gemini and return the response text ("" if the model returned nothing).

    Retries 429/5xx with exponential backoff. Raises `LLMError` for any other API error
    or when retries are exhausted. A missing API key raises `EnvironmentError`.
    """
    from google.genai.errors import APIError

    client = cfg.get_gemini_client()
    config: dict = {"temperature": temperature}
    if system_instruction:
        config["system_instruction"] = system_instruction
    if json_output:
        config["response_mime_type"] = "application/json"

    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(model=model_name, contents=prompt, config=config)
            return (response.text or "").strip()          # .text can be None (blocked / empty)
        except APIError as e:
            code = getattr(e, "code", None)
            if code in RETRY_CODES and attempt < max_retries:
                wait = 2 ** attempt
                log.warning(f"⚠️  Gemini error {code}; coba lagi dalam {wait}s ({attempt}/{max_retries})...")
                time.sleep(wait)
                continue
            raise LLMError(str(e)) from e
    raise LLMError("Gemini: percobaan ulang habis.")


def stream_text(
    prompt: str,
    model_name: str = cfg.GEMINI_MODEL,
    system_instruction: str | None = None,
    temperature: float = 0.15,
    max_retries: int = 3,
) -> Iterator[str]:
    """Yield the response text piece by piece as Gemini produces it.

    Retries 429/5xx with backoff, but only before the first piece has been yielded (after that a retry
    would repeat text the reader already saw). Raises `LLMError` on API errors; a missing API key
    raises `EnvironmentError`.
    """
    from google.genai.errors import APIError

    client = cfg.get_gemini_client()
    config: dict = {"temperature": temperature}
    if system_instruction:
        config["system_instruction"] = system_instruction

    for attempt in range(1, max_retries + 1):
        started = False
        try:
            for chunk in client.models.generate_content_stream(model=model_name, contents=prompt, config=config):
                text = chunk.text or ""
                if text:
                    started = True
                    yield text
            return
        except APIError as e:
            code = getattr(e, "code", None)
            if not started and code in RETRY_CODES and attempt < max_retries:
                wait = 2 ** attempt
                log.warning(f"⚠️  Gemini error {code}; coba lagi dalam {wait}s ({attempt}/{max_retries})...")
                time.sleep(wait)
                continue
            raise LLMError(str(e)) from e
    raise LLMError("Gemini: percobaan ulang habis.")


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_response(text: str) -> dict | list:
    """Parse model output as JSON, tolerating Markdown code fences and surrounding prose."""
    cleaned = _FENCE_RE.sub("", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Last resort: take the outermost {...} block.
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start:end + 1])
        raise
