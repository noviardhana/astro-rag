"""LLM-as-judge metrics for RAG answers (RAGAS-style, implemented directly on Gemini).

* Faithfulness  : share of the answer's factual claims that the retrieved excerpts support.
* Answer relevancy: how directly the answer addresses the question (1-5, rescaled to 0-1).

Both are judged with temperature 0 and JSON output. A judge call that fails or returns malformed
JSON yields `None` (not 0), so broken calls do not silently drag the averages down.
Caveat: when the judge model is the same as the answer model it tends to favour its own style;
set JUDGE_MODEL to a different model for a stricter evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from . import config as cfg
from .llm import LLMError, generate_text, parse_json_response

FAITHFULNESS_PROMPT = """\
You are a strict evaluator of retrieval-augmented answers.

Below are numbered SOURCE EXCERPTS and an ANSWER written from them.

TASK
1. List every distinct factual claim made in the ANSWER. Ignore section headings, citation markers
   such as [1], and sentences that only say the information is unavailable.
2. For each claim decide whether the SOURCE EXCERPTS support it. A claim is supported only if the
   excerpts state it or it follows directly from them. Facts that come from general knowledge but are
   not in the excerpts are NOT supported.

Respond with JSON only, in this exact shape:
{{"claims": [{{"claim": "<short claim>", "supported": true}}, ...]}}

SOURCE EXCERPTS
{contexts}

ANSWER
{answer}
"""

RELEVANCE_PROMPT = """\
You are a strict evaluator. Rate how directly and completely the ANSWER addresses the QUESTION,
regardless of whether the facts are correct and regardless of the language used.

Scale: 1 = off-topic or no attempt; 2 = mostly off-topic; 3 = partly addresses the question;
4 = addresses it well with minor gaps; 5 = fully and directly addresses it.

Respond with JSON only: {{"score": <1-5>, "reason": "<one short sentence>"}}

QUESTION
{question}

ANSWER
{answer}
"""

LLMFn = Callable[..., str]


@dataclass
class FaithfulnessResult:
    score: float | None                       # supported / total claims; None if not judged
    n_claims: int = 0
    n_supported: int = 0
    unsupported: list[str] = field(default_factory=list)
    error: str = ""


@dataclass
class RelevanceResult:
    score: float | None                       # (raw - 1) / 4, in 0..1
    raw: int | None = None
    reason: str = ""
    error: str = ""


def format_contexts(contexts: list[str]) -> str:
    """Number the excerpts exactly as the generator saw them: [1] ..., [2] ..."""
    return "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, 1))


def judge_faithfulness(
    answer: str,
    contexts: list[str],
    model: str = cfg.JUDGE_MODEL,
    llm: LLMFn = generate_text,
) -> FaithfulnessResult:
    """Faithfulness of `answer` to the `contexts` it was generated from."""
    prompt = FAITHFULNESS_PROMPT.format(contexts=format_contexts(contexts), answer=answer)
    try:
        data = parse_json_response(llm(prompt, model_name=model, temperature=0.0, json_output=True))
        claims = data["claims"]
        if not isinstance(claims, list):
            raise ValueError("'claims' bukan list")
        supported = [c for c in claims if bool(c.get("supported"))]
        unsupported = [str(c.get("claim", "")) for c in claims if not c.get("supported")]
    except (LLMError, ValueError, KeyError, TypeError, AttributeError) as e:
        return FaithfulnessResult(None, error=f"{type(e).__name__}: {e}")
    if not claims:
        return FaithfulnessResult(None, error="tidak ada klaim")
    return FaithfulnessResult(len(supported) / len(claims), len(claims), len(supported), unsupported)


def judge_relevance(
    question: str,
    answer: str,
    model: str = cfg.JUDGE_MODEL,
    llm: LLMFn = generate_text,
) -> RelevanceResult:
    """How well `answer` addresses `question`."""
    prompt = RELEVANCE_PROMPT.format(question=question, answer=answer)
    try:
        data = parse_json_response(llm(prompt, model_name=model, temperature=0.0, json_output=True))
        raw = int(data["score"])
        if not 1 <= raw <= 5:
            raise ValueError(f"skor {raw} di luar 1-5")
        return RelevanceResult((raw - 1) / 4, raw, str(data.get("reason", "")))
    except (LLMError, ValueError, KeyError, TypeError, AttributeError) as e:
        return RelevanceResult(None, error=f"{type(e).__name__}: {e}")
