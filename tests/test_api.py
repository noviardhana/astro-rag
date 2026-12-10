import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from api import create_app  # noqa: E402
from astro_rag.rag import RagAnswer, Source  # noqa: E402
from astro_rag.search_types import Hit  # noqa: E402


def make_client(tmp_path, **overrides):
    seen = {}

    def ask_fn(question, collection, **kw):
        seen.update(question=question, **kw)
        return RagAnswer(question, "Answer [1] and [4].", [Source("2020ApJ...1....1A", "Title", "ApJ", 2020, "ctx", 42)],
                         "standalone" if kw.get("history") else None)

    def search_fn(query, collection, **kw):
        seen.update(query=query, **kw)
        return [Hit(id="A::a0", text="chunk", meta={"bibcode": "A", "title": "T", "year": 2001, "citation_count": 3},
                    dense_rank=1, dense_score=0.9)]

    app = create_app(get_collection=lambda: object(), ask_fn=ask_fn, search_fn=search_fn,
                     bibtex_fn=lambda token, bibcodes: "@article{x}", feedback_path=tmp_path / "fb.jsonl", **overrides)
    return TestClient(app), seen


def test_health_and_topics(tmp_path):
    client, _ = make_client(tmp_path)
    assert client.get("/health").json()["status"] == "ok"
    assert "cosmology" in client.get("/topics").json()["topics"]


def test_ask_returns_sources_and_flags_invalid_citations(tmp_path):
    client, seen = make_client(tmp_path)
    r = client.post("/ask", json={"question": "Q?", "year_from": 2000, "min_citations": 10, "recency_weight": 0.3,
                                  "history": [{"question": "a", "answer": "b"}]})
    assert r.status_code == 200
    body = r.json()
    assert body["standalone_question"] == "standalone"
    assert body["sources"][0]["citation_count"] == 42 and body["sources"][0]["url"].startswith("https://ui.adsabs")
    assert body["citations"] == {"cited": [1, 4], "invalid": [4]}
    assert seen["filters"].year_from == 2000 and seen["filters"].min_citations == 10
    assert seen["recency_weight"] == 0.3 and seen["history"] == [("a", "b")]


def test_search_returns_scores(tmp_path):
    client, seen = make_client(tmp_path)
    body = client.post("/search", json={"query": "dark energy", "n_results": 3, "citation_weight": 0.1}).json()
    assert body["n_hits"] == 1 and body["hits"][0]["scores"]["dense"] == 0.9
    assert seen["citation_weight"] == 0.1


def test_validation_errors(tmp_path):
    client, _ = make_client(tmp_path)
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "q", "topic": "astrology"}).status_code == 422
    assert client.post("/ask", json={"question": "q", "year_from": 2020, "year_to": 2010}).status_code == 422
    assert client.post("/search", json={"query": "q", "recency_weight": -1}).status_code == 422


def test_bibtex_and_feedback(tmp_path, monkeypatch):
    from astro_rag import config as cfg
    monkeypatch.setattr(cfg, "get_ads_token", lambda: "tok")
    client, _ = make_client(tmp_path)
    r = client.post("/bibtex", json={"bibcodes": ["A"]})
    assert r.status_code == 200 and r.text == "@article{x}" and r.headers["content-type"].startswith("text/plain")

    ok = client.post("/feedback", json={"rating": "down", "question": "q", "comment": "bad"})
    assert ok.status_code == 200 and (tmp_path / "fb.jsonl").read_text(encoding="utf-8").count("\n") == 1
    assert client.post("/feedback", json={"rating": "meh", "question": "q"}).status_code == 422


def test_missing_index_gives_503(tmp_path, monkeypatch):
    from astro_rag import indexing as vector_store
    monkeypatch.setattr(vector_store, "get_collection",
                        lambda *a, **k: (_ for _ in ()).throw(vector_store.CollectionMissing("run index first")))
    client = TestClient(create_app(search_fn=lambda *a, **k: []))
    r = client.post("/search", json={"query": "q"})
    assert r.status_code == 503 and "run index first" in r.json()["detail"]
