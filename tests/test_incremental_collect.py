from datetime import date

import pandas as pd
import requests

from astro_rag import ads_cache as cache
from astro_rag.ads_client import collect_astronomy_data

TODAY = date(2026, 12, 2)
TOPICS = {"cosmology": "q1", "high_energy": "q2"}


class FakeFetcher:
    """Records every call and returns one paper per call, unique per (topic query, window, call)."""
    def __init__(self, fail_delta=False):
        self.calls, self.fail_delta = [], fail_delta

    def __call__(self, token, body, rows, year_from, year_to, entered_after=None):
        self.calls.append((body, year_from, year_to, entered_after))
        if entered_after and self.fail_delta:
            raise requests.HTTPError("400 bad query")
        tag = f"{body}-{year_from}-{entered_after or 'full'}"
        return pd.DataFrame([{"bibcode": tag, "title": "t", "abstract": "a", "year": str(year_from)}])


def run(tmp_path, fetcher, **kw):
    return collect_astronomy_data("tok", topics=TOPICS, rows_per_period=10, year_from=2000, year_to=2026,
                                  cache_dir=tmp_path, fetcher=fetcher, today=TODAY, sleep=lambda s: None, **kw)


def test_first_run_fetches_every_window_then_only_open_window_is_updated(tmp_path):
    f1 = FakeFetcher()
    run(tmp_path, f1)
    assert len(f1.calls) == 2 * 3                      # windows: 2000-09, 2010-19, 2020-26

    f2 = FakeFetcher()
    df = run(tmp_path, f2)
    assert len(f2.calls) == 2                          # only the open window, once per topic
    assert all(c[1:3] == (2020, 2026) and c[3] == "2026-12-01" for c in f2.calls)
    assert len(df) == 6 + 2                            # old records kept + new delta records merged


def test_refresh_ignores_cache(tmp_path):
    run(tmp_path, FakeFetcher())
    f = FakeFetcher()
    run(tmp_path, f, refresh=True)
    assert len(f.calls) == 6 and all(c[3] is None for c in f.calls)


def test_larger_rows_request_refetches_closed_windows(tmp_path):
    run(tmp_path, FakeFetcher())
    f = FakeFetcher()
    collect_astronomy_data("tok", topics=TOPICS, rows_per_period=50, year_from=2000, year_to=2026,
                           cache_dir=tmp_path, fetcher=f, today=TODAY, sleep=lambda s: None)
    assert len(f.calls) == 6


def test_delta_rejected_by_ads_falls_back_to_full_window(tmp_path):
    run(tmp_path, FakeFetcher())
    f = FakeFetcher(fail_delta=True)
    df = run(tmp_path, f)
    full = [c for c in f.calls if c[3] is None]
    assert len(full) == 2 and all(c[1:3] == (2020, 2026) for c in full)
    assert len(df) >= 6


def test_error_keeps_cached_window(tmp_path):
    run(tmp_path, FakeFetcher())

    def boom(*a, **k):
        raise RuntimeError("network down")
    df = run(tmp_path, boom)
    assert len(df) == 6                                # everything still served from cache


def test_duplicate_bibcode_across_topics_is_kept_once(tmp_path):
    def same(token, body, rows, year_from, year_to, entered_after=None):
        return pd.DataFrame([{"bibcode": f"B{year_from}", "title": "t", "abstract": "a", "year": str(year_from)}])
    df = run(tmp_path, same)
    assert df["bibcode"].is_unique and set(df["topic"]) == {"cosmology"}


def test_plan_fetch_rules():
    entry = {"rows": 10, "fetched_at": "2026-01-05", "records": []}
    assert cache.plan_fetch(None, 10, 1999, TODAY) == cache.FETCH
    assert cache.plan_fetch(entry, 10, 1999, TODAY) == cache.SKIP
    assert cache.plan_fetch(entry, 10, 2026, TODAY) == cache.DELTA
    assert cache.plan_fetch(entry, 20, 1999, TODAY) == cache.FETCH
    assert cache.plan_fetch(entry, 10, 1999, TODAY, refresh=True) == cache.FETCH
    assert cache.delta_start(entry) == "2026-01-04"


def test_cache_roundtrip_corrupt_and_schema(tmp_path):
    p = cache.window_path("cosmology", 2000, 2009, tmp_path)
    assert cache.load_window(p) is None
    cache.save_window(p, "cosmology", 2000, 2009, 10, [{"bibcode": "x"}], TODAY)
    assert cache.load_window(p)["records"] == [{"bibcode": "x"}]
    p.write_text("{not json", encoding="utf-8")
    assert cache.load_window(p) is None
    p.write_text('{"schema": 999, "records": []}', encoding="utf-8")
    assert cache.load_window(p) is None


def test_merge_records_new_replaces_old():
    merged = cache.merge_records([{"bibcode": "a", "v": 1}, {"bibcode": "b", "v": 1}],
                                 [{"bibcode": "b", "v": 2}, {"bibcode": "c", "v": 2}])
    assert {r["bibcode"]: r["v"] for r in merged} == {"a": 1, "b": 2, "c": 2}
