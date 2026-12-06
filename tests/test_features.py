"""Recency / citation boosts, citation counts, follow-up rewriting, streaming, BibTeX, feedback, logging."""
import json
import logging

import numpy as np
import pandas as pd
import pytest
import requests
from langchain_core.documents import Document

from astro_rag import ads_client as ads, bibtex, config as cfg, conversation, feedback, rag
from astro_rag import citation_counts as cc, pipeline
from astro_rag.bm25 import BM25Index
from astro_rag.chunking import chunk_from_content
from astro_rag.llm import LLMError
from astro_rag.logging_setup import setup_logging
from astro_rag.retrieval import apply_boosts
from astro_rag.search_types import Hit, SearchFilters
from astro_rag.vector_store import refresh_citation_metadata, store_to_chroma


def hit(hid, rerank=None, rrf=0.0, year=2000, cites=0):
    return Hit(id=hid, text="t", meta={"bibcode": hid, "year": year, "citation_count": cites},
               rerank_score=rerank, rrf_score=rrf)


# ---------- recency / citation boost ----------
def test_boost_off_returns_hits_untouched():
    hits = [hit("a", 2.0), hit("b", 1.0)]
    assert apply_boosts(hits) is hits
    assert hits[0].final_score is None


def test_recency_boost_can_overtake_a_slightly_more_relevant_old_paper():
    old, new, weak = hit("old", rerank=1.0, year=1995), hit("new", rerank=0.8, year=2025), hit("weak", rerank=0.0, year=2025)
    assert [h.id for h in apply_boosts([old, new, weak], 0.0, 0.0)] == ["old", "new", "weak"]
    ranked = apply_boosts([old, new, weak], recency_weight=0.5, current_year=2026)
    assert [h.id for h in ranked][:2] == ["new", "old"]            # relevance is scaled 0..1 over the candidates
    assert ranked[0].recency_score == pytest.approx(0.5 ** (1 / cfg.RECENCY_HALF_LIFE))
    assert ranked[0].final_score > ranked[1].final_score


def test_recency_is_zero_for_unknown_year_and_half_after_one_half_life():
    ranked = apply_boosts([hit("a", 1.0, year=0), hit("b", 1.0, year=2016)], recency_weight=1.0, current_year=2026)
    by_id = {h.id: h for h in ranked}
    assert by_id["a"].recency_score == 0.0
    assert by_id["b"].recency_score == pytest.approx(0.5)


def test_citation_boost_is_log_scaled_and_relative_to_candidates():
    ranked = apply_boosts([hit("low", 1.0, cites=10), hit("high", 0.9, cites=10_000), hit("weak", 0.0)], citation_weight=0.5)
    assert ranked[0].id == "high"
    assert ranked[0].authority_score == pytest.approx(1.0)
    assert 0 < ranked[1].authority_score < 1


def test_boost_uses_rrf_when_there_is_no_rerank_score_and_validates_weights():
    ranked = apply_boosts([hit("a", rrf=0.03), hit("b", rrf=0.01, year=2026)], recency_weight=2.0, current_year=2026)
    assert ranked[0].id == "b"
    with pytest.raises(ValueError):
        apply_boosts([hit("a")], recency_weight=-1)


# ---------- citation_count filter / metadata ----------
def test_min_citations_in_where_and_bm25_mask():
    f = SearchFilters(topic="cosmology", min_citations=50)
    assert f.to_chroma_where() == {"$and": [{"topic": "cosmology"}, {"citation_count": {"$gte": 50}}]}
    assert SearchFilters(min_citations=5).to_chroma_where() == {"citation_count": {"$gte": 5}}
    assert not SearchFilters(min_citations=5).is_empty()

    metas = [{"citation_count": 5}, {"citation_count": 500}, {}]
    index = BM25Index(["a", "b", "c"], ["dark energy"] * 3, metas)
    assert [i for i, _ in index.search("dark energy", 10, SearchFilters(min_citations=100))] == [1]
    assert len(index.search("dark energy", 10)) == 3


def test_chunk_metadata_citation_count_is_int():
    df = pd.DataFrame({"bibcode": ["A", "B"], "content": ["x " * 60, "y " * 60], "year": ["2001", "2002"],
                       "citation_count": ["12.0", None]})
    counts = [d.metadata["citation_count"] for d in chunk_from_content(df)]
    assert counts == [12, 0] and all(isinstance(c, int) for c in counts)


def test_fetch_counts_maps_missing_to_zero_and_skips_failed_batch(monkeypatch):
    def fake_get(token, params):
        if '"F"' in params["q"]:
            raise requests.HTTPError("boom")
        return {"response": {"docs": [{"bibcode": "A", "citation_count": 7}, {"bibcode": "B"}]}}
    monkeypatch.setattr(ads, "_ads_get", fake_get)
    out = cc.fetch_citation_counts("tok", ["A", "B", "C"], batch_size=3, delay=0)
    assert out == {"A": 7, "B": 0, "C": 0}
    assert cc.fetch_citation_counts("tok", ["F"], batch_size=1, delay=0) == {}


def test_counts_roundtrip_and_corrupt_file(tmp_path):
    path = tmp_path / "c.json"
    assert cc.load_counts(path) == {}
    cc.save_counts({"A": 3}, path)
    assert cc.load_counts(path) == {"A": 3}
    path.write_text("not json", encoding="utf-8")
    assert cc.load_counts(path) == {}


def test_refresh_citation_metadata_updates_in_place(tmp_path):
    def doc(bib):
        return Document(page_content="x", metadata={"bibcode": bib, "section": "abstract", "year": 2000,
                                                    "citation_count": 0, "title": "keep me",
                                                    "embedding": np.ones(4, dtype=np.float32)})
    col = store_to_chroma([doc("A"), doc("B")], persist_path=tmp_path, collection_name="test_col")
    assert refresh_citation_metadata(col, {"A": 40}) == 1
    metas = {m["bibcode"]: m for m in col.get(include=["metadatas"])["metadatas"]}
    assert metas["A"]["citation_count"] == 40 and metas["A"]["title"] == "keep me"   # other keys survive
    assert metas["B"]["citation_count"] == 0
    assert refresh_citation_metadata(col, {"A": 40}) == 0                              # idempotent


def test_run_citations_fetches_only_missing_and_survives_missing_index(tmp_path, monkeypatch):
    csv = tmp_path / "d.csv"
    pd.DataFrame({"bibcode": ["A", "B"], "abstract": ["x", "y"]}).to_csv(csv, index=False)
    store = tmp_path / "counts.json"
    cc.save_counts({"A": 1}, store)
    monkeypatch.setattr(cfg, "CITATIONS_PATH", store)
    monkeypatch.setattr(cc, "load_counts", lambda: json.loads(store.read_text(encoding="utf-8")))
    monkeypatch.setattr(cc, "save_counts", lambda m: store.write_text(json.dumps(m), encoding="utf-8"))
    asked = []
    monkeypatch.setattr(cc, "fetch_citation_counts", lambda token, todo, **k: asked.append(todo) or {b: 9 for b in todo})
    monkeypatch.setattr(cfg, "get_ads_token", lambda: "tok")
    import astro_rag.vector_store as vs
    monkeypatch.setattr(vs, "get_collection", lambda *a, **k: (_ for _ in ()).throw(vs.CollectionMissing("none")))
    assert pipeline.run_citations(csv) == {"A": 1, "B": 9}
    assert asked == [["B"]]


# ---------- follow-up questions ----------
def test_no_history_means_no_llm_call():
    def boom(*a, **k):
        raise AssertionError("must not be called")
    assert conversation.rewrite_question("What is dark energy?", [], llm=boom) == "What is dark energy?"


def test_rewrite_uses_history_and_cleans_output():
    seen = {}
    def llm(prompt, **k):
        seen["prompt"] = prompt
        return '"Explain further how Type Ia supernovae measure distances."\nextra line'
    out = conversation.rewrite_question("explain further", [("How are SN Ia used?", "As standard candles [1].")], llm=llm)
    assert out == "Explain further how Type Ia supernovae measure distances."
    assert "How are SN Ia used?" in seen["prompt"] and "explain further" in seen["prompt"]


def test_rewrite_falls_back_to_original_on_error_or_runaway_output():
    hist = [("q", "a")]
    def failing(*a, **k):
        raise LLMError("down")
    assert conversation.rewrite_question("more?", hist, llm=failing) == "more?"
    assert conversation.rewrite_question("more?", hist, llm=lambda *a, **k: "") == "more?"
    assert conversation.rewrite_question("more?", hist, llm=lambda *a, **k: "x" * 500) == "more?"


def test_history_is_limited_and_long_answers_shortened():
    hist = [(f"q{i}", "a" * 2000) for i in range(6)]
    text = conversation.format_history(hist, turns=2)
    assert "q5" in text and "q4" in text and "q3" not in text
    assert len(text) < 1400


def test_prepare_rag_searches_the_standalone_question(monkeypatch):
    calls = {}
    def fake_retrieve(q, collection, **k):
        calls.update(q=q, **k)
        return [Hit(id="A::a0", text="chunk", meta={"bibcode": "A", "title": "T", "pub": "J",
                                                    "year": 2020, "citation_count": 123})]
    monkeypatch.setattr(rag, "retrieve", fake_retrieve)
    monkeypatch.setattr(rag, "rewrite_question", lambda q, h, m: "standalone question")
    prepared = rag.prepare_rag("tell me more", object(), history=[("q", "a")], recency_weight=0.4, citation_weight=0.2)
    assert calls["q"] == "standalone question" and calls["recency_weight"] == 0.4 and calls["citation_weight"] == 0.2
    assert prepared.standalone_question == "standalone question" and prepared.question == "tell me more"
    assert "standalone question" in prepared.prompt and "tell me more" not in prepared.prompt
    assert prepared.sources[0].citation_count == 123
    assert prepared.sources[0].url.endswith("/abs/A/abstract")

    plain = rag.prepare_rag("fresh question", object())
    assert plain.standalone_question is None


def test_generate_answer_passes_history_and_reports_standalone(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda q, c, **k: [Hit("A::a0", "t", {"bibcode": "A"})])
    monkeypatch.setattr(rag, "rewrite_question", lambda q, h, m: "standalone")
    monkeypatch.setattr(rag, "call_gemini", lambda prompt, model: "Answer [1].")
    result = rag.generate_answer_with_rag("more", object(), history=[("q", "a")])
    assert result.answer == "Answer [1]." and result.standalone_question == "standalone"


# ---------- streaming ----------
def test_stream_gemini_pieces_error_and_empty(monkeypatch):
    monkeypatch.setattr(rag, "stream_text", lambda *a, **k: iter(["Hel", "lo"]))
    assert "".join(rag.stream_gemini("p")) == "Hello"

    def broken(*a, **k):
        yield "partial"
        raise LLMError("cut")
    monkeypatch.setattr(rag, "stream_text", broken)
    out = "".join(rag.stream_gemini("p"))
    assert out.startswith("partial") and out.endswith(rag.GENERATION_ERROR)

    monkeypatch.setattr(rag, "stream_text", lambda *a, **k: iter(()))
    assert "".join(rag.stream_gemini("p")) == rag.EMPTY_RESPONSE


def test_stream_text_retries_only_before_first_piece(monkeypatch):
    from google.genai.errors import APIError
    from astro_rag import llm

    class Chunk:
        def __init__(self, text): self.text = text

    attempts = {"n": 0}
    class Models:
        def generate_content_stream(self, **kw):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise APIError(503, {"error": {"message": "busy"}})
            yield Chunk("ok ")
            yield Chunk(None)
            yield Chunk("done")
    class Client:
        models = Models()
    monkeypatch.setattr(cfg, "get_gemini_client", lambda: Client())
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    assert "".join(llm.stream_text("p")) == "ok done" and attempts["n"] == 2

    class MidFail:
        def generate_content_stream(self, **kw):
            yield Chunk("a")
            raise APIError(503, {"error": {"message": "busy"}})
    Client.models = MidFail()
    gen = llm.stream_text("p")
    assert next(gen) == "a"
    with pytest.raises(LLMError):
        next(gen)


# ---------- BibTeX ----------
class FakeResponse:
    def __init__(self, status=200, export="@article{x}"):
        self.status_code, self._export = status, export
    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")
    def json(self):
        return {"export": self._export}


def test_bibtex_batches_dedupes_and_sends_token(monkeypatch):
    sent = []
    def post(url, json, headers, timeout):
        sent.append((url, json["bibcode"], headers["Authorization"]))
        return FakeResponse(export="@article{" + json["bibcode"][0] + "}")
    out = bibtex.export_bibtex("tok", ["A", "B", "A", "C", ""], batch_size=2, post=post)
    assert sent == [(cfg.ADS_EXPORT_URL, ["A", "B"], "Bearer tok"), (cfg.ADS_EXPORT_URL, ["C"], "Bearer tok")]
    assert out == "@article{A}\n\n@article{C}\n"
    assert bibtex.export_bibtex("tok", [], post=post) == ""


def test_bibtex_retries_5xx_then_raises_on_4xx(monkeypatch):
    monkeypatch.setattr(bibtex.time, "sleep", lambda s: None)
    replies = iter([FakeResponse(503), FakeResponse(200, "@ok{1}")])
    assert bibtex.export_bibtex("t", ["A"], post=lambda *a, **k: next(replies)).strip() == "@ok{1}"
    with pytest.raises(requests.HTTPError):
        bibtex.export_bibtex("t", ["A"], post=lambda *a, **k: FakeResponse(401))


# ---------- feedback ----------
def test_feedback_log_load_summary_and_validation(tmp_path):
    path = tmp_path / "fb.jsonl"
    feedback.log_feedback({"rating": "up", "question": "q1"}, path)
    feedback.log_feedback({"rating": "down", "question": "q2", "comment": "wrong"}, path)
    feedback.log_feedback({"rating": "down", "question": "q3"}, path)
    with path.open("a", encoding="utf-8") as f:
        f.write("garbage\n")
    records = feedback.load_feedback(path)
    assert len(records) == 3 and "timestamp" in records[0]
    s = feedback.summarize_feedback(records)
    assert (s["total"], s["up"], s["down"], s["approval"]) == (3, 1, 2, 0.333)
    assert [r["question"] for r in s["recent_down"]] == ["q3", "q2"]
    with pytest.raises(ValueError):
        feedback.log_feedback({"rating": "meh", "question": "q"}, path)
    with pytest.raises(ValueError):
        feedback.log_feedback({"rating": "up", "question": " "}, path)
    assert feedback.load_feedback(tmp_path / "none.jsonl") == []
    assert feedback.summarize_feedback([])["approval"] is None


# ---------- logging / CLI ----------
def test_setup_logging_is_idempotent_and_writes_plain_messages(capsys):
    import io
    buf = io.StringIO()
    logger = logging.getLogger("astro_rag")
    for h in [h for h in logger.handlers if getattr(h, "_astro_rag", False)]:
        logger.removeHandler(h)                    # other tests may already have configured it
    logger = setup_logging("INFO", stream=buf)
    setup_logging("INFO", stream=buf)
    n_handlers = len([h for h in logger.handlers if getattr(h, "_astro_rag", False)])
    logging.getLogger("astro_rag.test").info("✅ hello")
    assert n_handlers == 1 and buf.getvalue() == "✅ hello\n"


def test_cli_new_commands_and_options():
    import main
    args = main.build_parser().parse_args(
        ["ask", "q", "--recency", "0.3", "--citation-weight", "0.2", "--min-citations", "50", "--bibtex", "r.bib"])
    assert (args.recency, args.citation_weight, args.min_citations, str(args.bibtex)) == (0.3, 0.2, 50, "r.bib")
    assert main._filters(args).min_citations == 50
    args = main.build_parser().parse_args(["citations", "--refresh", "--no-update-index"])
    assert args.refresh and args.no_update_index
    assert main.build_parser().parse_args(["feedback"]).command == "feedback"
    bad = main.build_parser().parse_args(["search", "q", "--recency", "-1"])
    with pytest.raises(SystemExit):
        main._filters(bad)
