"""Multi-turn support: rewrite a follow-up question into a standalone one before retrieval.

Retrieval looks at one question at a time, so "explain that further" finds nothing useful. With the
previous turns as context, one cheap Gemini call turns it into e.g. "Explain further how Type Ia
supernovae are used as standard candles". Without history nothing is rewritten and no call is made.
"""
from __future__ import annotations

import logging
from typing import Callable, Sequence

from . import config as cfg
from .llm import generate_text

log = logging.getLogger(__name__)

Turn = tuple[str, str]          # (question, answer)

REWRITE_PROMPT = """\
Rewrite the FOLLOW-UP QUESTION as one standalone question that can be understood without the conversation.

Rules:
- Resolve pronouns and references ("it", "that method", "the second one") using the CONVERSATION.
- Keep the language of the FOLLOW-UP QUESTION (Indonesian stays Indonesian, English stays English).
- Do NOT answer the question and do not add facts that are not in the conversation.
- If the question is already standalone, return it unchanged.
- Output only the rewritten question, on a single line.

CONVERSATION
{history}

FOLLOW-UP QUESTION
{question}
"""

_MAX_ANSWER_CHARS = 600
_MAX_REWRITE_FACTOR = 4         # a rewrite much longer than the input is probably an answer, not a question


def format_history(history: Sequence[Turn], turns: int = cfg.HISTORY_TURNS) -> str:
    """The last `turns` exchanges as text; long answers are shortened."""
    lines = []
    for question, answer in list(history)[-turns:]:
        answer = " ".join(str(answer).split())
        if len(answer) > _MAX_ANSWER_CHARS:
            answer = answer[:_MAX_ANSWER_CHARS].rstrip() + " ..."
        lines.append(f"User: {question}\nAssistant: {answer}")
    return "\n\n".join(lines)


def rewrite_question(
    question: str,
    history: Sequence[Turn] | None,
    model_name: str = cfg.GEMINI_MODEL,
    turns: int = cfg.HISTORY_TURNS,
    llm: Callable[..., str] = generate_text,
) -> str:
    """Standalone version of `question` given the previous turns.

    Returns `question` unchanged when there is no history or when the rewrite fails or looks wrong,
    so a problem here never blocks answering.
    """
    if not history:
        return question
    prompt = REWRITE_PROMPT.format(history=format_history(history, turns), question=question)
    try:
        raw = llm(prompt, model_name=model_name, temperature=0.0)
    except Exception as e:                               # missing key, API error, ...
        log.warning(f"⚠️  Pertanyaan lanjutan tidak ditulis ulang ({e}); memakai pertanyaan asli.")
        return question
    lines = [ln.strip() for ln in (raw or "").splitlines() if ln.strip()]
    rewritten = lines[0].strip(" \"'`") if lines else ""
    if not rewritten or len(rewritten) > max(200, _MAX_REWRITE_FACTOR * len(question)):
        return question
    return rewritten
