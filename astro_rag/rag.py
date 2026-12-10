"""Stage 6 - RAG: retrieve (hybrid + rerank) -> build prompt -> generate (Gemini)."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Callable, Iterator, Sequence
from urllib.parse import quote
from . import config as cfg
from .llm import LLMError, generate_text, stream_text
from .retrieval import retrieve
from .search_types import SearchFilters

log = logging.getLogger(__name__)


# ===== conversation ==================================================
# Multi-turn support: rewrite a follow-up question into a standalone one before retrieval.
#
# Retrieval looks at one question at a time, so "explain that further" finds nothing useful. With the
# previous turns as context, one cheap Gemini call turns it into e.g. "Explain further how Type Ia
# supernovae are used as standard candles". Without history nothing is rewritten and no call is made.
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


# ===== citations ==================================================
# Check that the [n] citations in an answer point to papers that were actually provided.
# [1]  [2,4]  [1, 2]  [1-3]  [1–3]
_CITATION_RE = re.compile(r"\[(\d+(?:\s*[,\-–]\s*\d+)*)\]")
_MAX_RANGE = 50


@dataclass(frozen=True)
class CitationCheck:
    cited: tuple[int, ...]          # every distinct number cited in the answer
    invalid: tuple[int, ...]        # cited numbers outside 1..n_sources

    @property
    def has_citations(self) -> bool:
        return bool(self.cited)

    @property
    def all_valid(self) -> bool:
        return not self.invalid


def extract_citations(answer: str) -> set[int]:
    """All citation numbers in `answer`; ranges such as [1-3] are expanded to 1, 2, 3."""
    numbers: set[int] = set()
    for group in _CITATION_RE.findall(answer or ""):
        for part in re.split(r"\s*,\s*", group):
            if re.search(r"[-–]", part):
                lo_s, hi_s = re.split(r"\s*[-–]\s*", part, maxsplit=1)
                lo, hi = int(lo_s), int(hi_s)
                if lo <= hi and hi - lo <= _MAX_RANGE:
                    numbers.update(range(lo, hi + 1))
                else:
                    numbers.update((lo, hi))
            else:
                numbers.add(int(part))
    return numbers


def check_citations(answer: str, n_sources: int) -> CitationCheck:
    """Compare the citations in `answer` with the `n_sources` papers that were provided."""
    cited = extract_citations(answer)
    invalid = sorted(n for n in cited if not 1 <= n <= n_sources)
    return CitationCheck(tuple(sorted(cited)), tuple(invalid))


SYSTEM_INSTRUCTION = (
    "You are AstroRAG, an expert scientific AI assistant specialising in astronomy, "
    "astrophysics, and cosmology. You answer questions with precision and clarity, "
    "strictly grounded in the provided paper excerpts (abstracts and, where available, full-text passages). "
    "You never fabricate facts, invent citations, or speculate beyond what the excerpts state. "
    "If the excerpts do not contain enough information to answer, say so explicitly. "
    "Always reply in the language of the user's question."
)

NO_INFO_ANSWER = "The available excerpts do not contain enough information to answer this question."
GENERATION_ERROR = "An error occurred while generating the answer. Please try again."
EMPTY_RESPONSE = "The model returned an empty response. Please rephrase the question."

PROMPT_TEMPLATE = """\
## ROLE
You are AstroRAG — a scientific AI assistant specialising in astronomy, astrophysics, and cosmology.
Your sole knowledge source for this answer is the numbered paper excerpts provided below
(abstracts and, where available, passages from the full text).

## STRICT RULES
1. ONLY use information explicitly stated in the excerpts. Do not use prior knowledge.
2. ALWAYS cite the paper number(s) supporting each claim, e.g. [1] or [2,4].
3. If no excerpt contains sufficient information, say so in one sentence:
   "The available excerpts do not contain enough information to answer this question."
   (translated into the language of the question).
4. Do NOT speculate, infer beyond the text, or fill gaps with general knowledge.
5. Do NOT repeat the question or the excerpts verbatim in your answer.
6. Write the whole answer in the SAME LANGUAGE as the USER QUESTION (for example, an Indonesian
   question gets an Indonesian answer, including the section headings). Keep paper titles,
   acronyms, and technical terms in their original form.

## ANSWER FORMAT
Structure your response as follows:

**Direct Answer** (8–10 sentences summarising the core answer)

**Supporting Evidence** (cite excerpts inline, e.g. [1], [2,4])
- Explain the key findings from the papers that support your answer.
- Expand an acronym or define a technical term ONLY if the excerpts themselves do so.

**Caveats & Open Questions** (only if relevant)
- Note limitations, conflicting findings, or areas still under investigation.

---

## RETRIEVED PAPER EXCERPTS
{context_string}

---

## USER QUESTION
{query_text}

## YOUR ANSWER
"""


@dataclass
class Source:
    bibcode: str
    title: str
    pub: str
    year: int = 0
    context: str = ""        # exact excerpt text given to the LLM (used by the faithfulness judge)
    citation_count: int = 0  # 0 when unknown (run `python main.py citations`)

    @property
    def url(self) -> str:
        """Page of the paper on NASA ADS."""
        return f"https://ui.adsabs.harvard.edu/abs/{quote(self.bibcode, safe='')}/abstract"


@dataclass
class RagAnswer:
    question: str
    answer: str
    sources: list[Source] = field(default_factory=list)
    standalone_question: str | None = None     # set when a follow-up question was rewritten before retrieval

    def __str__(self) -> str:
        if not self.sources:
            return self.answer
        src = "\n".join(
            f"[{i}] {s.title} ({s.year or 'n/a'}) — {s.pub} | {s.bibcode}"
            for i, s in enumerate(self.sources, 1)
        )
        return f"{self.answer}\n\n=== SOURCES USED ===\n{src}"


def _year(meta: dict) -> int:
    try:
        return int(float(meta.get("year") or 0))
    except (TypeError, ValueError):
        return 0


def _count(meta: dict) -> int:
    try:
        return max(0, int(float(meta.get("citation_count") or 0)))
    except (TypeError, ValueError):
        return 0


def retrieve_and_augment_prompt(
    query_text: str,
    collection,
    n_results: int = 5,
    filters: SearchFilters | None = None,
    hybrid: bool = True,
    rerank: bool = True,
    max_chunks_per_paper: int = cfg.MAX_CHUNKS_PER_PAPER,
    recency_weight: float = 0.0,
    citation_weight: float = 0.0,
) -> tuple[str | None, list[Source]]:
    """Retrieve chunks (hybrid + rerank), group them per paper, and build the prompt.

    Papers are ordered by relevance (number [1] = most relevant). Several chunks of the same
    paper are merged into one numbered entry, so `n_results` means "n distinct papers".
    Returns (prompt | None, list of Source).
    """
    log.info(f"\nStep 1: Query -> '{query_text}' (hybrid={hybrid}, rerank={rerank}, filter={filters})")
    hits = retrieve(query_text, collection, filters=filters, hybrid=hybrid, rerank=rerank,
                    recency_weight=recency_weight, citation_weight=citation_weight)

    grouped: dict[str, dict] = {}
    for hit in hits:                                   # `hits` is already sorted best-first
        key = hit.meta.get("bibcode") or hit.id
        if key not in grouped:
            if len(grouped) >= n_results:
                continue
            grouped[key] = {"meta": hit.meta, "chunks": []}
        if len(grouped[key]["chunks"]) < max_chunks_per_paper:
            grouped[key]["chunks"].append(hit.text)

    log.info(f"Step 2: {len(hits)} chunk kandidat -> {len(grouped)} paper berbeda.")
    if not grouped:
        return None, []

    parts: list[str] = []
    sources: list[Source] = []
    for i, paper in enumerate(grouped.values(), 1):
        m = paper["meta"]
        context = " [...] ".join(paper["chunks"])
        src = Source(m.get("bibcode", "N/A"), m.get("title", "Unknown Title"),
                     m.get("pub", "Unknown Journal"), _year(m), context, _count(m))
        sources.append(src)
        parts.append(
            f"[{i}] {src.title} ({src.year or 'Unknown'}) — {src.pub}\n"
            f"Bibcode: {src.bibcode}\n{context}"
        )

    prompt = PROMPT_TEMPLATE.format(
        context_string="\n\n---\n\n".join(parts), query_text=query_text,
    ).strip()
    log.info("Step 3: Prompt berhasil disusun.")
    return prompt, sources


def call_gemini(prompt: str, model_name: str = cfg.GEMINI_MODEL, max_retries: int = 3) -> str:
    """Call Gemini for the final answer; always returns a str (error text instead of raising)."""
    try:
        text = generate_text(prompt, model_name, system_instruction=SYSTEM_INSTRUCTION,
                             temperature=0.15, max_retries=max_retries)
    except LLMError as e:
        log.error(f"❌ Gemini API error: {e}")
        return GENERATION_ERROR
    return text or EMPTY_RESPONSE


@dataclass
class PreparedRag:
    """Everything needed to generate an answer: the prompt, its sources and the question actually searched."""
    prompt: str | None                 # None when nothing was retrieved
    sources: list[Source]
    question: str                      # the user's question
    standalone_question: str | None = None   # rewritten follow-up (None if it was not rewritten)


def prepare_rag(
    query_text: str,
    collection,
    n_results: int = 5,
    model_name: str = cfg.GEMINI_MODEL,
    filters: SearchFilters | None = None,
    hybrid: bool = True,
    rerank: bool = True,
    recency_weight: float = 0.0,
    citation_weight: float = 0.0,
    history: Sequence[Turn] | None = None,
) -> PreparedRag:
    """Retrieval half of the pipeline: rewrite a follow-up (if any), retrieve, build the prompt.

    Split from generation so a UI can stream the answer after the sources are known.
    """
    standalone = rewrite_question(query_text, history, model_name) if history else query_text
    prompt, sources = retrieve_and_augment_prompt(
        standalone, collection, n_results, filters=filters, hybrid=hybrid, rerank=rerank,
        recency_weight=recency_weight, citation_weight=citation_weight,
    )
    return PreparedRag(prompt, sources, query_text, standalone if standalone != query_text else None)


def stream_gemini(prompt: str, model_name: str = cfg.GEMINI_MODEL, max_retries: int = 3) -> Iterator[str]:
    """Yield the answer piece by piece; an API failure becomes a message in the stream instead of an exception."""
    produced = False
    try:
        for piece in stream_text(prompt, model_name, system_instruction=SYSTEM_INSTRUCTION,
                                 temperature=0.15, max_retries=max_retries):
            produced = True
            yield piece
    except LLMError as e:
        log.error(f"❌ Gemini API error: {e}")
        yield ("\n\n" if produced else "") + GENERATION_ERROR
        return
    if not produced:
        yield EMPTY_RESPONSE


def generate_answer_with_rag(
    query_text: str,
    collection,
    n_results: int = 5,
    model_name: str = cfg.GEMINI_MODEL,
    filters: SearchFilters | None = None,
    hybrid: bool = True,
    rerank: bool = True,
    recency_weight: float = 0.0,
    citation_weight: float = 0.0,
    history: Sequence[Turn] | None = None,
) -> RagAnswer:
    """Full RAG pipeline: (rewrite follow-up) -> retrieve (hybrid + rerank) -> augment -> generate.

    `history` is a list of previous (question, answer) pairs; when given, `query_text` is first rewritten
    into a standalone question (`RagAnswer.standalone_question`).
    """
    prepared = prepare_rag(query_text, collection, n_results, model_name, filters, hybrid, rerank,
                           recency_weight, citation_weight, history)
    if prepared.prompt is None:
        return RagAnswer(query_text, NO_INFO_ANSWER, [], prepared.standalone_question)

    log.info(f"Step 4: Mengirim prompt ke {model_name}...")
    answer = call_gemini(prepared.prompt, model_name)
    log.info("Step 5: Jawaban diterima.\n")
    return RagAnswer(query_text, answer, prepared.sources, prepared.standalone_question)
