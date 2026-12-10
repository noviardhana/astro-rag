"""Model cadangan Gemini dan filter tahun terbalik di Gradio (tanpa jaringan)."""
from types import SimpleNamespace

import pytest

from astro_rag import config as cfg, llm, rag


@pytest.fixture
def calls(monkeypatch):
    """Model utama selalu gagal, cadangan berhasil; catat urutan model yang dicoba."""
    used = []

    def once(prompt, model_name, **kwargs):
        used.append(model_name)
        if model_name != "backup":
            raise llm.LLMError("down")
        return "ok"

    def stream(prompt, model_name, **kwargs):
        yield once(prompt, model_name)

    monkeypatch.setattr(cfg, "GEMINI_FALLBACKS", ("backup",))
    monkeypatch.setattr(llm, "_generate_once", once)
    monkeypatch.setattr(llm, "_stream_once", stream)
    return used


def test_default_model_falls_back(calls):
    assert llm.generate_text("p") == "ok"
    assert calls == [cfg.GEMINI_MODEL, "backup"]


def test_stream_falls_back_before_first_piece(calls):
    assert list(llm.stream_text("p")) == ["ok"]
    assert calls == [cfg.GEMINI_MODEL, "backup"]


def test_no_fallback_for_judge_or_custom_model(calls):
    with pytest.raises(llm.LLMError):
        llm.generate_text("p", json_output=True)
    with pytest.raises(llm.LLMError):
        llm.generate_text("p", "custom-model")
    assert calls == [cfg.GEMINI_MODEL, "custom-model"]


def test_stream_does_not_switch_model_midway(monkeypatch):
    used = []

    def stream(prompt, model_name, **kwargs):
        used.append(model_name)
        yield "partial"
        raise llm.LLMError("cut")

    monkeypatch.setattr(cfg, "GEMINI_FALLBACKS", ("backup",))
    monkeypatch.setattr(llm, "_stream_once", stream)
    with pytest.raises(llm.LLMError):
        list(llm.stream_text("p"))
    assert used == [cfg.GEMINI_MODEL]


def test_gradio_swaps_reversed_years_and_accepts_empty_citations(monkeypatch):
    pytest.importorskip("gradio")
    import app_gradio as g

    seen = {}

    def fake_prepare(question, collection, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(prompt=None)

    monkeypatch.setattr(rag, "prepare_rag", fake_prepare)
    monkeypatch.setattr(g, "load_collection", lambda: None)
    list(g.submit("q", [], {}, 5, "", 2020, 2000, 0, 0, None, True, True, False, "m"))
    filters = seen["filters"]
    assert (filters.year_from, filters.year_to, filters.min_citations) == (2000, 2020, None)
