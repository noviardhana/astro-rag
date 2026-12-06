import pandas as pd
import pytest

from astro_rag import fulltext as ft
from astro_rag.ads_client import extract_arxiv_id


def test_extract_arxiv_id_variants():
    assert extract_arxiv_id(["2016PhRvL.116f1102A", "arXiv:1602.03837", "10.1103/x"]) == "1602.03837"
    assert extract_arxiv_id(["1602.03837v2"]) == "1602.03837"
    assert extract_arxiv_id(["arXiv:astro-ph/9805201"]) == "astro-ph/9805201"
    assert extract_arxiv_id([], ["2016arXiv160203837A"]) == "1602.03837"
    assert extract_arxiv_id(["10.1086/300499"]) == ""
    assert extract_arxiv_id(None, None) == ""


def test_clean_fulltext_dehyphenates_joins_lines_and_cuts_references():
    body = "We detect exo-\nplanets with\nthe transit method.\n\nSecond paragraph here.\n\n12\narXiv:1602.03837v1 [astro-ph]\n"
    filler = "More text. " * 200
    raw = body + filler + "\n\nReferences\n[1] Smith 2001.\n[2] Jones 2002.\n"
    out = ft.clean_fulltext(raw, max_chars=100_000)
    assert "exoplanets with the transit method." in out
    assert "Second paragraph here." in out and "\n\n" in out
    assert "References" not in out and "Smith" not in out
    assert "arXiv:" not in out and "\n12\n" not in out


def test_clean_fulltext_keeps_early_references_word_and_truncates():
    raw = "References are discussed here.\n\nReferences\n" + "x " * 10
    assert "discussed here" in ft.clean_fulltext(raw)           # heading in the first 40% is not a bibliography
    long = ("para " * 50 + "\n\n") * 100
    out = ft.clean_fulltext(long, max_chars=1000)
    assert len(out) <= 1000 and ft.clean_fulltext("") == "" and ft.clean_fulltext(None) == ""


def test_pdf_to_text_roundtrip():
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Dark energy accelerates the expansion.")
    text = ft.pdf_to_text(doc.tobytes())
    assert "Dark energy accelerates the expansion." in text


def test_select_papers_filters_and_orders():
    df = pd.DataFrame({"bibcode": ["a", "b", "c", "d", "e"], "year": ["1990", "2020", "2010", "2015", "2021"],
                       "topic": ["cosmology"] * 4 + ["high_energy"]})
    ids = {"a": "1", "b": "2", "c": "3", "d": "", "e": "5"}
    status = {"c": ft.OK, "a": ft.ERROR}
    assert [b for b, _ in ft.select_papers(df, ids, status)] == ["e", "b"]       # newest first; c done, a failed, d no preprint
    assert [b for b, _ in ft.select_papers(df, ids, status, retry_failed=True)] == ["e", "b", "a"]
    assert [b for b, _ in ft.select_papers(df, ids, {}, topic="cosmology", year_from=2000)] == ["b", "c"]
    assert [b for b, _ in ft.select_papers(df, ids, {}, year_to=2000)] == ["a"]


def test_fetch_fulltexts_resumable_and_status(tmp_path, monkeypatch):
    monkeypatch.setattr(ft.cfg, "FULLTEXT_MIN_CHARS", 20)
    calls = []

    def downloader(arxiv_id, session=None):
        calls.append(arxiv_id)
        if arxiv_id == "404":
            return None
        if arxiv_id == "boom":
            raise RuntimeError("timeout")
        return b"pdf"

    extractor = lambda pdf: "Some real paragraph of text that is long enough.\n\n" * 3
    todo = [("A&A/1", "ok1"), ("B", "404"), ("C", "boom"), ("D", "ok2")]
    counts = ft.fetch_fulltexts(todo, tmp_path, limit=3, delay=0, downloader=downloader, extractor=extractor)
    assert counts == {"ok": 1, "missing": 1, "error": 1} and calls == ["ok1", "404", "boom"]
    assert "real paragraph" in ft.load_fulltext("A&A/1", tmp_path)
    assert ft.load_status(tmp_path) == {"A&A/1": "ok", "B": "missing", "C": "error"}
    assert ft.load_fulltext("B", tmp_path) == ""

    df = pd.DataFrame({"bibcode": ["A&A/1", "B", "C", "D"], "year": ["2000"] * 4, "topic": ["x"] * 4})
    ids = {"A&A/1": "ok1", "B": "404", "C": "boom", "D": "ok2"}
    assert [b for b, _ in ft.select_papers(df, ids, ft.load_status(tmp_path))] == ["D"]   # resume: only D left


def test_arxiv_id_map_roundtrip(tmp_path):
    p = tmp_path / "ids.json"
    assert ft.load_arxiv_ids(p) == {}
    ft.save_arxiv_ids({"b": "1.1", "a": ""}, p)
    assert ft.load_arxiv_ids(p) == {"a": "", "b": "1.1"}
