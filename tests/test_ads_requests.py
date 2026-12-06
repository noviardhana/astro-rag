import requests

from astro_rag import ads_client as ads


def http_error(status):
    resp = requests.Response()
    resp.status_code = status
    return requests.HTTPError(f"{status}", response=resp)


def test_get_ads_papers_builds_entdate_query_and_cleans(monkeypatch):
    captured = {}

    def fake_get(token, params):
        captured.update(params)
        return {"response": {"docs": [
            {"bibcode": "A", "title": ["T1"], "author": ["X", "Y"], "year": "2020", "abstract": "abs", "keyword": ["k1", "k2"]},
            {"bibcode": "B", "title": ["T2"], "year": "2020", "abstract": "   "},
        ]}}

    monkeypatch.setattr(ads, "_ads_get", fake_get)
    df = ads.get_ads_papers("tok", "dark matter", 5, 2020, 2029, entered_after="2026-11-01")
    assert "year:[2020 TO 2029]" in captured["q"] and "entdate:[2026-11-01 TO " in captured["q"]
    assert captured["fq"] == "property:refereed"
    assert list(df["bibcode"]) == ["A"] and df.loc[0, "title"] == "T1" and df.loc[0, "keyword"] == "k1, k2"

    ads.get_ads_papers("tok", "x", 5, 2020, 2029)
    assert "entdate" not in captured["q"]


def test_get_ads_papers_empty_or_no_abstract_column(monkeypatch):
    monkeypatch.setattr(ads, "_ads_get", lambda t, p: {"response": {"docs": []}})
    assert ads.get_ads_papers("t", "x").empty
    monkeypatch.setattr(ads, "_ads_get", lambda t, p: {"response": {"docs": [{"bibcode": "A"}]}})
    assert ads.get_ads_papers("t", "x").empty


def test_resolve_arxiv_ids_batches_defaults_and_falls_back_on_400(monkeypatch):
    calls = []

    def fake_get(token, params):
        calls.append(params["fl"])
        if "identifier" in params["fl"]:
            raise http_error(400)
        return {"response": {"docs": [{"bibcode": "A", "alternate_bibcode": ["2016arXiv160203837A"]}]}}

    monkeypatch.setattr(ads, "_ads_get", fake_get)
    out = ads.resolve_arxiv_ids("tok", ["A", "B", "C"], batch_size=2, delay=0)
    assert out == {"A": "1602.03837", "B": "", "C": ""}               # unknown bibcodes are remembered as ""
    assert calls[0] == "bibcode,identifier,alternate_bibcode" and calls[1] == "bibcode,alternate_bibcode"


def test_resolve_arxiv_ids_skips_failed_batch(monkeypatch):
    def fake_get(token, params):
        raise http_error(500)
    monkeypatch.setattr(ads, "_ads_get", fake_get)
    assert ads.resolve_arxiv_ids("tok", ["A"], delay=0) == {}          # not cached -> retried next time
