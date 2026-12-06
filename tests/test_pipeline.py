import numpy as np
import pandas as pd
import pytest

from astro_rag import evaluation, fulltext as ft, pipeline
from astro_rag.rag import GENERATION_ERROR, NO_INFO_ANSWER, RagAnswer, Source
from astro_rag.testset import EvalItem
from astro_rag.vector_store import get_collection, indexed_keys

ABSTRACT = "Dark energy and the accelerated expansion of the universe are studied with supernovae. " * 3


def fake_embed(chunks, *a, **k):
    for c in chunks:
        c.metadata["embedding"] = np.ones(4, dtype=np.float32)
    return chunks


def write_dataset(path, bibcodes):
    pd.DataFrame({"bibcode": bibcodes, "title": [f"Title {b}" for b in bibcodes], "abstract": [ABSTRACT] * len(bibcodes),
                  "keyword": ["cosmology"] * len(bibcodes), "pub": ["ApJ"] * len(bibcodes),
                  "year": ["2001"] * len(bibcodes), "topic": ["cosmology"] * len(bibcodes)}).to_csv(path, index=False)


@pytest.fixture
def env(tmp_path, monkeypatch):
    import astro_rag.embedding as emb
    monkeypatch.setattr(emb, "embed_chunks", fake_embed)
    monkeypatch.setattr(ft.cfg, "FULLTEXT_DIR", tmp_path / "ft")
    monkeypatch.setattr(ft.cfg, "ARXIV_IDS_PATH", tmp_path / "ids.json")
    return tmp_path


def test_incremental_index_with_fulltext(env, monkeypatch):
    csv, chroma, ftdir = env / "d.csv", env / "chroma", env / "ft"
    monkeypatch.setattr(ft, "load_fulltext", lambda b, directory=ftdir: ft.fulltext_path(b, ftdir).read_text("utf-8")
                        if ft.fulltext_path(b, ftdir).exists() else "")
    monkeypatch.setattr(ft, "load_arxiv_ids", lambda path=env / "ids.json": {"A": "1.1"})
    write_dataset(csv, ["A", "B"])

    pipeline.run_index(csv, chroma)                                    # abstracts only
    col = get_collection(persist_path=chroma)
    assert {k[1] for k in indexed_keys(col)} == {"abstract"} and {k[0] for k in indexed_keys(col)} == {"A", "B"}
    n0 = col.count()

    ftdir.mkdir(); ft.fulltext_path("A", ftdir).write_text("Full text paragraph about dark energy. " * 100, "utf-8")
    pipeline.run_index(csv, chroma, update=True, with_fulltext=True)  # only A's full text is new
    col = get_collection(persist_path=chroma)
    assert ("A", "fulltext") in indexed_keys(col) and ("B", "fulltext") not in indexed_keys(col)
    assert col.count() > n0
    n1 = col.count()
    ft_meta = [m for m in col.get(include=["metadatas"])["metadatas"] if m["section"] == "fulltext"]
    assert ft_meta and all(m["arxiv_id"] == "1.1" and m["year"] == 2001 for m in ft_meta)

    pipeline.run_index(csv, chroma, update=True, with_fulltext=True)  # nothing new -> no change
    assert get_collection(persist_path=chroma).count() == n1

    write_dataset(csv, ["A", "B", "C"])                                # one new paper
    pipeline.run_index(csv, chroma, update=True, with_fulltext=True)
    assert ("C", "abstract") in indexed_keys(get_collection(persist_path=chroma))


def test_update_on_missing_collection_builds_from_scratch(env, monkeypatch):
    monkeypatch.setattr(ft, "load_arxiv_ids", lambda path=None: {})
    csv = env / "d.csv"
    write_dataset(csv, ["A"])
    pipeline.run_index(csv, env / "chroma2", update=True)
    assert get_collection(persist_path=env / "chroma2").count() > 0


def make_rag(answers):
    def rag_fn(q, coll, n_results, model_name, filters, hybrid, rerank):
        a = answers[q]
        return a if isinstance(a, RagAnswer) else RagAnswer(q, a, [Source("B1", "T", "J", 2000, "ctx one")])
    return rag_fn


def test_evaluate_answers_statuses_and_judge(monkeypatch):
    from astro_rag.judge import FaithfulnessResult, RelevanceResult
    seen = {}

    def faith(answer, contexts, model):
        seen["ctx"] = contexts
        return FaithfulnessResult(0.5, 2, 1, ["bad claim"])

    monkeypatch.setattr(evaluation, "judge_faithfulness", faith)
    monkeypatch.setattr(evaluation, "judge_relevance", lambda q, a, m: RelevanceResult(1.0, 5, "good"))
    items = [EvalItem(id=f"q{i}", question=f"Q{i}", gold_answer="g", relevance_terms=(("x",),)) for i in range(4)]
    rag = make_rag({"Q0": "Answer [1].", "Q1": "Bad cite [3].", "Q2": RagAnswer("Q2", NO_INFO_ANSWER, []),
                    "Q3": GENERATION_ERROR})
    df = evaluation.evaluate_answers(None, items, judge=True, delay=0, similarity=False, rag_fn=rag)
    assert list(df["status"]) == ["ok", "ok", "abstained", "error"]
    assert list(df["citations_valid"][:2]) == [True, False] and df.loc[1, "invalid_citations"] == "3"
    assert seen["ctx"] == ["ctx one"]                                   # judge sees the exact generator context
    assert df.loc[0, "faithfulness"] == 0.5 and df.loc[0, "unsupported_claims"] == "bad claim"
    assert pd.isna(df.loc[2, "faithfulness"]) and pd.isna(df.loc[3, "faithfulness"])

    s = evaluation.summarize(None, df)["answers"]
    assert s["overall"]["faithfulness"] == 0.5 and s["overall"]["citations_valid"] == 0.5
    assert s["status"] == {"ok": 2, "abstained": 1, "error": 1}


def test_cli_parser_accepts_new_options():
    import main
    p = main.build_parser()
    a = p.parse_args(["collect", "--refresh"]); assert a.refresh
    a = p.parse_args(["fulltext", "--limit", "5", "--retry-failed", "--topic", "cosmology"]); assert a.limit == 5 and a.retry_failed
    a = p.parse_args(["index", "--update", "--fulltext"]); assert a.update and a.fulltext
    a = p.parse_args(["evaluate", "--mode", "retrieval", "--limit", "3", "--no-judge"]); assert a.mode == "retrieval" and a.no_judge
