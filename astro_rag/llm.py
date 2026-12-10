"""Thin Gemini wrapper shared by the RAG generator and the evaluation judge."""
from __future__ import annotations

import logging
import json
import re
import time
from typing import Iterator

import httpx

from . import config as cfg

log = logging.getLogger(__name__)

RETRY_CODES = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """Raised when the Gemini call fails after all retries."""


def _generate_once(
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
        except httpx.HTTPError as e:                      # jaringan putus / timeout
            raise LLMError(f"Gangguan jaringan: {e}") from e
    raise LLMError("Gemini: percobaan ulang habis.")


def _stream_once(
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
        except httpx.HTTPError as e:                      # jaringan putus / timeout
            raise LLMError(f"Gangguan jaringan: {e}") from e
    raise LLMError("Gemini: percobaan ulang habis.")

def _candidates(model_name: str) -> list[str]:
    if model_name != cfg.GEMINI_MODEL:      # model pilihan sendiri: tanpa cadangan
        return [model_name]
    return [model_name, *[m for m in cfg.GEMINI_FALLBACKS if m != model_name]]


def generate_text(prompt: str, model_name: str = cfg.GEMINI_MODEL, **kwargs) -> str:
    """Try `model_name`, then each fallback model, until one succeeds."""
    last: LLMError | None = None
    # json_output hanya dipakai judge: jangan diam-diam menilai dengan model lain
    models = [model_name] if kwargs.get("json_output") else _candidates(model_name)
    for m in models:
        try:
            return _generate_once(prompt, m, **kwargs)
        except LLMError as e:
            last = e
            log.warning(f"⚠️  Model {m} gagal ({e}); mencoba model cadangan...")
    raise last


def stream_text(prompt: str, model_name: str = cfg.GEMINI_MODEL, **kwargs) -> Iterator[str]:
    """Like generate_text, but only falls back before the first piece has been yielded."""
    last: LLMError | None = None
    for m in _candidates(model_name):
        started = False
        try:
            for piece in _stream_once(prompt, m, **kwargs):
                started = True
                yield piece
            return
        except LLMError as e:
            if started:
                raise
            last = e
            log.warning(f"⚠️  Model {m} gagal ({e}); mencoba model cadangan...")
    raise last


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