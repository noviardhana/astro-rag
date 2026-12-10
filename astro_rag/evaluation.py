"""Stage 7 - Evaluation: retrieval metrics, LLM-judged answer quality, citation validity.

Three independent layers, so a regression can be traced to the right component:

1. Retrieval (no LLM)  : hit@k, precision@k, nDCG@k, MRR (+ recall@k with explicit gold papers).
2. Answer quality (LLM): faithfulness to the retrieved excerpts and answer relevancy, judged by Gemini.
3. Answer hygiene      : citation validity ([n] must point to a provided paper) and, for
                         reference only, embedding similarity to the gold answer.

Outputs (derived from `--output`): `<name>.csv` (answers), `<name>_retrieval.csv`, `<name>_summary.json`."""
from __future__ import annotations

import json
import logging
import math
import numpy as np
import pandas as pd
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from . import config as cfg
from .llm import LLMError, generate_text, parse_json_response
from .rag import EMPTY_RESPONSE, GENERATION_ERROR, check_citations, generate_answer_with_rag
from .retrieval import retrieve
from .search_types import Hit, SearchFilters
from .testset import EvalItem, load_testset

log = logging.getLogger(__name__)


# ===== retrieval_eval ==================================================
# Retrieval-only evaluation: does a relevant paper show up in the top-k? (no LLM involved)
#
# Chunk hits are collapsed to a paper ranking (first appearance of each bibcode), each paper is
# labelled relevant / not relevant using the test set rules (see `testset.py`), and standard rank
# metrics are computed per question.
DEFAULT_KS = (1, 3, 5, 10)


@dataclass(frozen=True)
class RankedPaper:
    bibcode: str
    title: str
    text: str            # title + all retrieved chunks of this paper


def rank_papers(hits: list[Hit], max_papers: int | None = None) -> list[RankedPaper]:
    """Collapse best-first chunk hits into a best-first list of distinct papers."""
    order: list[str] = []
    titles: dict[str, str] = {}
    texts: dict[str, list[str]] = {}
    for hit in hits:
        key = hit.meta.get("bibcode") or hit.id
        if key not in texts:
            order.append(key)
            titles[key] = hit.meta.get("title", "")
            texts[key] = []
        texts[key].append(hit.text)
    papers = [RankedPaper(k, titles[k], titles[k] + " " + " ".join(texts[k])) for k in order]
    return papers[:max_papers] if max_papers else papers


def label_papers(item: EvalItem, papers: list[RankedPaper]) -> list[bool]:
    """Relevance flag per ranked paper: explicit bibcodes win, otherwise the keyword rule."""
    if item.relevant_bibcodes:
        gold = set(item.relevant_bibcodes)
        return [p.bibcode in gold for p in papers]
    return [item.matches_terms(p.text) for p in papers]


def hit_at_k(rels: list[bool], k: int) -> float:
    """1.0 if any of the top-k papers is relevant."""
    return float(any(rels[:k]))


def precision_at_k(rels: list[bool], k: int) -> float:
    """Fraction of the top-k papers that are relevant (k counts missing ranks as non-relevant)."""
    return sum(rels[:k]) / k


def recall_at_k(rels: list[bool], k: int, n_relevant: int) -> float:
    """Fraction of all known relevant papers found in the top-k (needs explicit relevant_bibcodes)."""
    return sum(rels[:k]) / n_relevant if n_relevant else 0.0


def reciprocal_rank(rels: list[bool]) -> float:
    """1 / rank of the first relevant paper (0 if none)."""
    for rank, rel in enumerate(rels, 1):
        if rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(rels: list[bool], k: int, n_relevant: int | None = None) -> float:
    """Binary nDCG@k.

    The ideal ranking puts all known relevant papers first. With explicit `relevant_bibcodes`
    that is `n_relevant`; with keyword rules it is the number of relevant papers in the retrieved
    pool, so the score measures ordering quality (relevant papers early), not corpus coverage.
    """
    gains = rels[:k]
    dcg = sum(1.0 / math.log2(i + 2) for i, rel in enumerate(gains) if rel)
    total = n_relevant if n_relevant is not None else sum(rels)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, total)))
    return dcg / ideal if ideal else 0.0


def score_item(item: EvalItem, rels: list[bool], ks: tuple[int, ...] = DEFAULT_KS) -> dict:
    """All metrics for one question given its per-rank relevance flags."""
    explicit = len(item.relevant_bibcodes) or None
    row: dict = {"mrr": reciprocal_rank(rels)}
    for k in ks:
        row[f"hit@{k}"] = hit_at_k(rels, k)
        row[f"precision@{k}"] = precision_at_k(rels, k)
        row[f"ndcg@{k}"] = ndcg_at_k(rels, k, explicit)
        if explicit:
            row[f"recall@{k}"] = recall_at_k(rels, k, explicit)
    return row


def evaluate_retrieval(
    collection,
    items: list[EvalItem],
    ks: tuple[int, ...] = DEFAULT_KS,
    hybrid: bool = True,
    rerank: bool = True,
    retriever: Callable[..., list[Hit]] = retrieve,
) -> pd.DataFrame:
    """Run retrieval for every test question and return one row of metrics per question."""
    rows = []
    for n, item in enumerate(items, 1):
        filters = None
        if item.year_from is not None or item.year_to is not None:
            filters = SearchFilters(year_from=item.year_from, year_to=item.year_to)
        hits = retriever(item.question, collection, filters=filters, hybrid=hybrid, rerank=rerank)
        papers = rank_papers(hits, max_papers=max(ks))
        rels = label_papers(item, papers)
        rows.append({
            "id": item.id, "language": item.language, "topic": item.topic, "question": item.question,
            "n_papers": len(papers),
            "relevance": "".join("1" if r else "0" for r in rels),
            **score_item(item, rels, ks),
        })
        log.info(f"  [{n}/{len(items)}] {item.id} MRR={rows[-1]['mrr']:.2f} "
              f"hit@{ks[-1]}={rows[-1][f'hit@{ks[-1]}']:.0f}  rel={rows[-1]['relevance']}")
    return pd.DataFrame(rows)


# ===== judge ==================================================
# LLM-as-judge metrics for RAG answers (RAGAS-style, implemented directly on Gemini).
#
# * Faithfulness  : share of the answer's factual claims that the retrieved excerpts support.
# * Answer relevancy: how directly the answer addresses the question (1-5, rescaled to 0-1).
#
# Both are judged with temperature 0 and JSON output. A judge call that fails or returns malformed
# JSON yields `None` (not 0), so broken calls do not silently drag the averages down.
# Caveat: when the judge model is the same as the answer model it tends to favour its own style;
# set JUDGE_MODEL to a different model for a stricter evaluation.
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


MODES = ("retrieval", "answer", "all")


def sibling_path(path: Path, suffix: str, ext: str | None = None) -> Path:
    """`data/x.csv` + "_retrieval" -> `data/x_retrieval.csv` (ext overrides the extension)."""
    path = Path(path)
    return path.with_name(f"{path.stem}{suffix}{ext or path.suffix}")


def evaluate_rag_answers(
    model_answers: list[str],
    gold_answers: list[str],
    eval_model=None,
    verbose: bool = True,
) -> tuple[list[float], float]:
    """Cosine similarity (SentenceTransformer) between model answers and gold answers.

    This only measures textual closeness, not correctness; treat it as a rough reference signal.
    """
    from sentence_transformers import util

    from .indexing import get_embed_model, with_prefix

    if len(model_answers) != len(gold_answers):
        raise ValueError(f"Jumlah tidak sama: {len(model_answers)} jawaban model "
                         f"vs {len(gold_answers)} gold answer.")
    eval_model = eval_model or get_embed_model()

    scores = []
    for i, (pred, gold) in enumerate(zip(model_answers, gold_answers), 1):
        # E5 recommends the "query: " prefix on both texts for similarity tasks
        e_pred = eval_model.encode(with_prefix(pred, "query"), convert_to_tensor=True, normalize_embeddings=True)
        e_gold = eval_model.encode(with_prefix(gold, "query"), convert_to_tensor=True, normalize_embeddings=True)
        sim = util.cos_sim(e_pred, e_gold).item()
        scores.append(sim)
        if verbose:
            log.info(f"Q{i}: Similarity = {sim:.3f}")
    return scores, float(np.mean(scores)) if scores else float("nan")


def _is_failed_generation(answer: str) -> bool:
    return answer in (GENERATION_ERROR, EMPTY_RESPONSE)


def evaluate_answers(
    collection,
    items: list[EvalItem],
    n_results: int = 5,
    hybrid: bool = True,
    rerank: bool = True,
    judge: bool = True,
    judge_model: str = cfg.JUDGE_MODEL,
    answer_model: str = cfg.GEMINI_MODEL,
    delay: float = 1.0,
    similarity: bool = True,
    rag_fn=generate_answer_with_rag,
) -> pd.DataFrame:
    """Generate an answer for each question and score it; one row per question.

    A row is marked `status="abstained"` when nothing was retrieved (no sources) and
    `status="error"` when generation failed; both are excluded from the quality means.
    """
    rows = []
    for n, item in enumerate(items, 1):
        filters = None
        if item.year_from is not None or item.year_to is not None:
            filters = SearchFilters(year_from=item.year_from, year_to=item.year_to)
        result = rag_fn(item.question, collection, n_results=n_results, model_name=answer_model,
                        filters=filters, hybrid=hybrid, rerank=rerank)

        row = {"id": item.id, "language": item.language, "topic": item.topic, "question": item.question,
               "gold_answer": item.gold_answer, "rag_answer": result.answer,
               "n_sources": len(result.sources), "status": "ok"}
        if _is_failed_generation(result.answer):
            row["status"] = "error"
        elif not result.sources:
            row["status"] = "abstained"

        if row["status"] == "ok":
            cites = check_citations(result.answer, len(result.sources))
            row.update(has_citations=cites.has_citations, citations_valid=cites.all_valid,
                       invalid_citations=",".join(map(str, cites.invalid)))
            if judge:
                faith = judge_faithfulness(result.answer, [s.context for s in result.sources], judge_model)
                rel = judge_relevance(item.question, result.answer, judge_model)
                row.update(faithfulness=faith.score, n_claims=faith.n_claims, n_supported=faith.n_supported,
                           unsupported_claims=" | ".join(faith.unsupported),
                           answer_relevancy=rel.score, relevancy_reason=rel.reason,
                           judge_error=" ; ".join(e for e in (faith.error, rel.error) if e))
        rows.append(row)
        log.info(f"  [{n}/{len(items)}] {item.id} status={row['status']} "
              f"faith={row.get('faithfulness')} rel={row.get('answer_relevancy')}")
        time.sleep(delay)

    df = pd.DataFrame(rows)
    if similarity and (df["status"] == "ok").any():
        ok = df["status"] == "ok"
        scores, _ = evaluate_rag_answers(df.loc[ok, "rag_answer"].tolist(),
                                         df.loc[ok, "gold_answer"].tolist(), verbose=False)
        df.loc[ok, "similarity"] = scores
    return df


def _means(df: pd.DataFrame, cols: list[str]) -> dict[str, float | None]:
    """Mean of each numeric column, ignoring missing values; None if nothing to average."""
    out = {}
    for c in cols:
        if c in df.columns:
            values = pd.to_numeric(df[c], errors="coerce").dropna()
            out[c] = round(float(values.mean()), 4) if len(values) else None
    return out


def summarize(retrieval: pd.DataFrame | None, answers: pd.DataFrame | None) -> dict:
    """Aggregate per-question rows into overall and per-language means."""
    summary: dict = {}
    if retrieval is not None and not retrieval.empty:
        cols = [c for c in retrieval.columns if c.startswith(("hit@", "precision@", "ndcg@", "recall@")) or c == "mrr"]
        summary["retrieval"] = {"n": len(retrieval), "overall": _means(retrieval, cols),
                                "by_language": {lang: _means(g, cols) for lang, g in retrieval.groupby("language")}}
    if answers is not None and not answers.empty:
        cols = ["faithfulness", "answer_relevancy", "citations_valid", "has_citations", "similarity"]
        ok = answers[answers["status"] == "ok"].copy()
        for c in ("citations_valid", "has_citations"):
            if c in ok.columns:
                ok[c] = ok[c].astype(float)
        status = answers["status"].value_counts().to_dict()
        summary["answers"] = {"n": len(answers), "status": status, "overall": _means(ok, cols),
                              "by_language": {lang: _means(g, cols) for lang, g in ok.groupby("language")}}
        if "judge_error" in answers.columns:
            summary["answers"]["judge_errors"] = int((answers["judge_error"].fillna("") != "").sum())
    return summary


def print_summary(summary: dict) -> None:
    """Readable console table of the summary dict."""
    print("\n=== RINGKASAN EVALUASI ===")
    for part, title in (("retrieval", "Retrieval"), ("answers", "Jawaban")):
        if part not in summary:
            continue
        block = summary[part]
        extra = f" | status: {block['status']}" if "status" in block else ""
        print(f"\n{title} (n={block['n']}){extra}")
        langs = block["by_language"]
        names = ["overall", *langs]
        metrics = list(block["overall"])
        header = f"{'metrik':<20}" + "".join(f"{n:>10}" for n in names)
        print(header)
        for m in metrics:
            cells = [block["overall"].get(m)] + [langs[l].get(m) for l in langs]
            print(f"{m:<20}" + "".join(f"{'-' if v is None else format(v, '.3f'):>10}" for v in cells))


def run_evaluation(
    collection,
    mode: str = "all",
    testset_path: Path = cfg.EVAL_SET_PATH,
    limit: int | None = None,
    n_results: int = 5,
    ks: tuple[int, ...] = DEFAULT_KS,
    hybrid: bool = True,
    rerank: bool = True,
    judge: bool = True,
    judge_model: str = cfg.JUDGE_MODEL,
    delay: float = 1.0,
    output: Path = cfg.EVAL_PATH,
) -> dict:
    """Run the evaluation, write the CSV / JSON outputs, print and return the summary."""
    if mode not in MODES:
        raise ValueError(f"mode harus salah satu dari {MODES}")
    items = load_testset(testset_path, limit)
    log.info(f"\n=== EVALUASI RAG: {len(items)} pertanyaan | mode={mode} | hybrid={hybrid} rerank={rerank} ===")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    retrieval_df = answers_df = None
    if mode in ("retrieval", "all"):
        log.info("\n-- Retrieval --")
        retrieval_df = evaluate_retrieval(collection, items, ks, hybrid, rerank)
        retrieval_df.to_csv(sibling_path(output, "_retrieval"), index=False, encoding="utf-8")
    if mode in ("answer", "all"):
        log.info("\n-- Jawaban --")
        answers_df = evaluate_answers(collection, items, n_results, hybrid, rerank,
                                      judge=judge, judge_model=judge_model, delay=delay)
        answers_df.to_csv(output, index=False, encoding="utf-8")

    summary = summarize(retrieval_df, answers_df)
    summary["config"] = {"mode": mode, "hybrid": hybrid, "rerank": rerank, "n_results": n_results,
                         "judge": judge and mode != "retrieval", "judge_model": judge_model,
                         "embed_model": cfg.EMBED_MODEL_NAME, "rerank_model": cfg.RERANK_MODEL_NAME, 
                         "answer_model": cfg.GEMINI_MODEL, "questions": len(items)}
    summary_path = sibling_path(output, "_summary", ".json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(summary)
    log.info(f"\n💾 Hasil disimpan di: {output.parent} ({output.stem}*)")
    return summary
