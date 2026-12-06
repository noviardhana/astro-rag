"""Stage 7 - Evaluation: retrieval metrics, LLM-judged answer quality, citation validity.

Three independent layers, so a regression can be traced to the right component:

1. Retrieval (no LLM)  : hit@k, precision@k, nDCG@k, MRR (+ recall@k with explicit gold papers).
2. Answer quality (LLM): faithfulness to the retrieved excerpts and answer relevancy, judged by Gemini.
3. Answer hygiene      : citation validity ([n] must point to a provided paper) and, for
                         reference only, embedding similarity to the gold answer.

Outputs (derived from `--output`): `<name>.csv` (answers), `<name>_retrieval.csv`, `<name>_summary.json`.
"""
from __future__ import annotations

import logging
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from .citations import check_citations
from .judge import judge_faithfulness, judge_relevance
from .rag import EMPTY_RESPONSE, GENERATION_ERROR, generate_answer_with_rag
from .retrieval_eval import DEFAULT_KS, evaluate_retrieval
from .search_types import SearchFilters
from .testset import EvalItem, load_testset

log = logging.getLogger(__name__)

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

    from .embedding import get_embed_model, with_prefix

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
                         "embed_model": cfg.EMBED_MODEL_NAME, "questions": len(items)}
    summary_path = sibling_path(output, "_summary", ".json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(summary)
    log.info(f"\n💾 Hasil disimpan di: {output.parent} ({output.stem}*)")
    return summary
