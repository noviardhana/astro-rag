import pandas as pd
import pytest

from astro_rag.ads import build_year_windows
from astro_rag.indexing import _year_int, chunk_from_content
from astro_rag.rag import check_citations, extract_citations
from astro_rag.indexing import clean_text
from astro_rag.retrieval import reciprocal_rank_fusion
from astro_rag.search_types import SearchFilters


def test_build_year_windows_decades_and_clipping():
    assert build_year_windows(1950, 1972) == [(1950, 1959), (1960, 1969), (1970, 1972)]
    assert build_year_windows(2000, 2000) == [(2000, 2000)]
    with pytest.raises(ValueError):
        build_year_windows(2000, 1999)


def test_clean_text():
    assert clean_text("a  {b}\n\t[c]  d – e") == "a b c d - e"
    assert clean_text(None) == ""


def test_year_int():
    assert _year_int("1999") == 1999 and _year_int("1999.0") == 1999
    assert _year_int(None) == 0 and _year_int("abc") == 0 and _year_int("12") == 0

def test_to_int():
    from astro_rag.search_types import to_int
    assert to_int("1999.0") == 1999
    assert to_int(None) == 0 and to_int("abc") == 0 and to_int(-3) == 0


def test_chunk_from_content_metadata_and_section():
    df = pd.DataFrame({"bibcode": ["A", "B"], "title": ["t1", "t2"], "year": ["2001", "bad"],
                       "content": ["word " * 400, "short text"], "topic": ["cosmology", "high_energy"]})
    docs = chunk_from_content(df, chunk_size=300, chunk_overlap=30, section="fulltext")
    assert len([d for d in docs if d.metadata["bibcode"] == "A"]) > 1
    assert all(d.metadata["section"] == "fulltext" for d in docs)
    assert {d.metadata["year"] for d in docs} == {2001, 0}
    with pytest.raises(ValueError):
        chunk_from_content(df.iloc[0:0])


def test_rrf_prefers_items_ranked_high_in_both_lists():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert fused["a"] == pytest.approx(fused["b"]) and fused["a"] > fused["c"] > 0
    assert fused["d"] < fused["a"]


def test_search_filters_where():
    assert SearchFilters().to_chroma_where() is None
    assert SearchFilters(topic="cosmology").to_chroma_where() == {"topic": "cosmology"}
    w = SearchFilters(topic="x", year_from=2000).to_chroma_where()
    assert {"year": {"$gte": 2000}} in w["$and"] and {"year": {"$lte": 9999}} in w["$and"]
    with pytest.raises(ValueError):
        SearchFilters(year_from=2010, year_to=2000)


def test_citations():
    assert extract_citations("A [1] and B [2,4], C [1, 2], D [5-7].") == {1, 2, 4, 5, 6, 7}
    assert extract_citations("no cites, list [a] and [1.5]") == set()
    check = check_citations("x [1] y [3] z [9]", n_sources=3)
    assert check.cited == (1, 3, 9) and check.invalid == (9,) and not check.all_valid and check.has_citations
    assert check_citations("nothing", 3).has_citations is False
    assert check_citations("zero [0]", 3).invalid == (0,)