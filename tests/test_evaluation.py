import json
import math

import pandas as pd
import pytest

from astro_rag import evaluation as judge, evaluation as re_
from astro_rag.evaluation import sibling_path, summarize
from astro_rag.llm import parse_json_response
from astro_rag.search_types import Hit
from astro_rag import config as cfg
from astro_rag.testset import EvalItem, example_questions, load_testset


def item(**kw):
    base = dict(id="q", question="Q?", gold_answer="G", relevance_terms=(("dark energy",),))
    base.update(kw)
    return EvalItem(**base)


def hit(bib, text, title="T"):
    return Hit(id=f"{bib}::a0", text=text, meta={"bibcode": bib, "title": title})


# ---------- test set ----------
def test_shipped_testset_is_valid():
    items = load_testset(cfg.EVAL_SET_PATH)
    assert 30 <= len(items) <= 50
    assert len({i.id for i in items}) == len(items)
    assert sum(i.language == "id" for i in items) >= 5
    assert {i.topic for i in items} == set(cfg.ASTRONOMY_TOPICS)
    assert all(i.relevance_terms for i in items) and len(example_questions()) == 6


def test_load_testset_validation(tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text('{"id":"a","question":"q","gold_answer":"g"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="relevance_terms"):
        load_testset(p)
    row = {"id": "a", "question": "q", "gold_answer": "g", "relevance_terms": [["x"]]}
    p.write_text(json.dumps(row) + "\n# comment\n\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplikat"):
        load_testset(p)
    p.write_text(json.dumps(row) + "\n{bad json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON"):
        load_testset(p)
    p.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert load_testset(p, limit=1)[0].relevance_terms == (("x",),)


def test_matches_terms_and_of_or_groups():
    it = item(relevance_terms=(("dark energy",), ("accelerat", "expansion")))
    assert it.matches_terms("Dark Energy drives accelerating expansion")
    assert not it.matches_terms("dark energy only")
    assert not item(relevance_terms=()).matches_terms("anything")


# ---------- rank metrics ----------
def test_metrics_hand_computed():
    rels = [False, True, False, True]
    assert re_.hit_at_k(rels, 1) == 0 and re_.hit_at_k(rels, 2) == 1
    assert re_.precision_at_k(rels, 4) == 0.5 and re_.precision_at_k(rels, 10) == 0.2
    assert re_.reciprocal_rank(rels) == 0.5 and re_.reciprocal_rank([False]) == 0
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    ideal = 1 + 1 / math.log2(3)
    assert re_.ndcg_at_k(rels, 4) == pytest.approx(dcg / ideal)
    assert re_.ndcg_at_k([True, True], 5) == pytest.approx(1.0)
    assert re_.ndcg_at_k([False, False], 5) == 0.0
    assert re_.recall_at_k(rels, 2, n_relevant=4) == 0.25
    assert re_.ndcg_at_k([True], 3, n_relevant=3) < 1.0          # explicit gold set: missing papers cost


def test_rank_papers_dedupes_keeping_best_rank():
    hits = [hit("A", "a1"), hit("B", "b1"), hit("A", "a2"), hit("C", "c1")]
    papers = re_.rank_papers(hits)
    assert [p.bibcode for p in papers] == ["A", "B", "C"]
    assert "a1" in papers[0].text and "a2" in papers[0].text
    assert len(re_.rank_papers(hits, max_papers=2)) == 2


def test_label_papers_explicit_bibcodes_override_terms():
    papers = re_.rank_papers([hit("A", "dark energy"), hit("B", "nothing")])
    assert re_.label_papers(item(), papers) == [True, False]
    assert re_.label_papers(item(relevant_bibcodes=("B",)), papers) == [False, True]
    row = re_.score_item(item(relevant_bibcodes=("B", "Z")), [False, True], ks=(1, 2))
    assert row["recall@2"] == 0.5 and "recall@2" not in re_.score_item(item(), [True], ks=(2,))


def test_evaluate_retrieval_uses_filters_and_flags():
    seen = {}

    def fake(q, coll, filters=None, hybrid=True, rerank=True):
        seen["filters"], seen["flags"] = filters, (hybrid, rerank)
        return [hit("A", "irrelevant"), hit("B", "about dark energy")]

    df = re_.evaluate_retrieval(None, [item(year_from=2022)], ks=(1, 3), hybrid=False, rerank=True, retriever=fake)
    assert seen["filters"].year_from == 2022 and seen["flags"] == (False, True)
    r = df.iloc[0]
    assert r["relevance"] == "01" and r["hit@1"] == 0 and r["hit@3"] == 1 and r["mrr"] == 0.5
    assert r["precision@3"] == pytest.approx(1 / 3)


# ---------- LLM judge ----------
def fake_llm(payload):
    return lambda prompt, **kw: payload if isinstance(payload, str) else json.dumps(payload)


def test_faithfulness_scores_supported_share():
    llm = fake_llm({"claims": [{"claim": "a", "supported": True}, {"claim": "b", "supported": True},
                               {"claim": "c", "supported": False}, {"claim": "d", "supported": True}]})
    r = judge.judge_faithfulness("ans [1]", ["ctx"], llm=llm)
    assert r.score == 0.75 and r.n_claims == 4 and r.unsupported == ["c"]


def test_faithfulness_handles_fences_empty_and_bad_output():
    fenced = '```json\n{"claims": [{"claim": "a", "supported": true}]}\n```'
    assert judge.judge_faithfulness("a", ["c"], llm=fake_llm(fenced)).score == 1.0
    assert judge.judge_faithfulness("a", ["c"], llm=fake_llm({"claims": []})).score is None
    bad = judge.judge_faithfulness("a", ["c"], llm=fake_llm("not json at all"))
    assert bad.score is None and bad.error


def test_relevance_rescales_and_validates():
    assert judge.judge_relevance("q", "a", llm=fake_llm({"score": 5, "reason": "ok"})).score == 1.0
    assert judge.judge_relevance("q", "a", llm=fake_llm({"score": 1})).score == 0.0
    assert judge.judge_relevance("q", "a", llm=fake_llm({"score": 3})).score == 0.5
    assert judge.judge_relevance("q", "a", llm=fake_llm({"score": 9})).score is None
    assert judge.judge_relevance("q", "a", llm=fake_llm({"nope": 1})).score is None


def test_llm_error_yields_none_not_zero():
    from astro_rag.llm import LLMError

    def failing(prompt, **kw):
        raise LLMError("429")
    assert judge.judge_faithfulness("a", ["c"], llm=failing).score is None
    assert judge.judge_relevance("q", "a", llm=failing).score is None


def test_contexts_are_numbered_like_the_prompt():
    assert judge.format_contexts(["x", "y"]) == "[1] x\n\n[2] y"
    assert parse_json_response('text {"a": 1} tail') == {"a": 1}


# ---------- aggregation ----------
def test_summarize_excludes_failed_rows_and_groups_by_language():
    ret = pd.DataFrame({"language": ["en", "id"], "mrr": [1.0, 0.5], "hit@5": [1.0, 0.0]})
    ans = pd.DataFrame({
        "language": ["en", "en", "id", "id"], "status": ["ok", "ok", "abstained", "error"],
        "faithfulness": [1.0, 0.5, None, None], "answer_relevancy": [1.0, None, None, None],
        "citations_valid": [True, False, None, None], "judge_error": ["", "x", "", ""]})
    s = summarize(ret, ans)
    assert s["retrieval"]["overall"] == {"mrr": 0.75, "hit@5": 0.5}
    assert s["retrieval"]["by_language"]["id"]["mrr"] == 0.5
    a = s["answers"]
    assert a["overall"]["faithfulness"] == 0.75 and a["overall"]["answer_relevancy"] == 1.0
    assert a["overall"]["citations_valid"] == 0.5 and a["status"]["abstained"] == 1 and a["judge_errors"] == 1


def test_sibling_path(tmp_path):
    assert sibling_path(tmp_path / "x.csv", "_retrieval").name == "x_retrieval.csv"
    assert sibling_path(tmp_path / "x.csv", "_summary", ".json").name == "x_summary.json"
