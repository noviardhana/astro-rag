"""Gradio web interface (alternative to app.py). Same features: streaming answers, follow-up questions,
filters and weights, sources with citation counts, BibTeX export and thumbs up / down.

    python app_gradio.py          # http://localhost:7860

Used as `app.py` in a Hugging Face Gradio Space (see deploy/make_space.py --sdk gradio). Set APP_PASSWORD to
require a password (any user name).
"""
from __future__ import annotations

import hmac
import inspect
import logging
import os
import tempfile
from urllib.parse import quote

import gradio as gr

from astro_rag import config as cfg
from astro_rag.logging_setup import setup_logging
from astro_rag.search_types import SearchFilters
from astro_rag.testset import example_questions

setup_logging()
log = logging.getLogger(__name__)

ALL_TOPICS = ""
FULL_RANGE = (1950, cfg.ADS_END_YEAR)
TOPIC_CHOICES = [("Semua topik", ALL_TOPICS)] + [(k.replace("_", " ").title(), k) for k in cfg.ASTRONOMY_TOPICS]
_cache: dict = {}


def load_collection():
    """Open ChromaDB and warm the models once per process (the first question is not slow afterwards)."""
    if "collection" not in _cache:
        from astro_rag.bm25 import get_bm25_index
        from astro_rag.embedding import get_embed_model
        from astro_rag.vector_store import get_collection

        collection = get_collection()
        get_embed_model()
        get_bm25_index(collection)
        _cache["collection"] = collection
    return _cache["collection"]


def ads_url(bibcode: str) -> str:
    return f"https://ui.adsabs.harvard.edu/abs/{quote(bibcode, safe='')}/abstract"


def sources_markdown(sources) -> str:
    """The numbered source list appended under an answer."""
    lines = []
    for i, s in enumerate(sources, 1):
        year = f" ({s.year})" if s.year else ""
        cites = f" · {s.citation_count:,} sitasi" if s.citation_count else ""
        lines.append(f"**[{i}]** [{s.title}]({ads_url(s.bibcode)}){year} — {s.pub}{cites}  \n`{s.bibcode}`")
    return "\n\n---\n**📚 Sumber**\n\n" + "\n\n".join(lines)


def history_pairs(meta: dict) -> list[tuple[str, str]]:
    """Previous (question, raw answer) pairs, oldest first; used to rewrite follow-up questions."""
    return [(m["question"], m["answer"]) for _, m in sorted(meta.items())]


def submit(message, history, meta, n_results, topic, year_from, year_to, recency, citation_weight,
           min_citations, hybrid, rerank, follow_up, model_name):
    """Answer one question. A generator: each yield streams the partial answer to the chat window."""
    message = (message or "").strip()
    history, meta = list(history or []), dict(meta or {})
    if not message:
        yield history, "", meta
        return

    history.append({"role": "user", "content": message})
    in_full_range = (int(year_from), int(year_to)) == FULL_RANGE
    filters = SearchFilters(
        topic=topic or None,
        year_from=None if in_full_range else int(year_from),
        year_to=None if in_full_range else int(year_to),
        min_citations=int(min_citations) or None,
    )
    model_name = (model_name or "").strip() or cfg.GEMINI_MODEL
    try:
        from astro_rag.rag import prepare_rag, stream_gemini

        yield history + [{"role": "assistant", "content": "⏳ Mencari paper relevan..."}], "", meta
        prepared = prepare_rag(
            message, load_collection(), n_results=int(n_results), model_name=model_name, filters=filters,
            hybrid=hybrid, rerank=rerank, recency_weight=float(recency), citation_weight=float(citation_weight),
            history=history_pairs(meta) if follow_up else None,
        )
        if prepared.prompt is None:
            history.append({"role": "assistant", "content":
                            "Tidak ada paper yang cocok dengan filter saat ini. Coba longgarkan topik atau rentang tahun."})
            yield history, "", meta
            return

        prefix = f"🔁 *Dicari sebagai: {prepared.standalone_question}*\n\n" if prepared.standalone_question else ""
        answer = ""
        history.append({"role": "assistant", "content": prefix})
        for piece in stream_gemini(prepared.prompt, model_name):
            answer += piece
            history[-1]["content"] = prefix + answer
            yield history, "", meta

        history[-1]["content"] = prefix + answer + sources_markdown(prepared.sources)
        meta[len(history) - 1] = {
            "question": message, "standalone": prepared.standalone_question, "answer": answer,
            "sources": prepared.sources,
            "settings": {"n_results": int(n_results), "topic": topic or None, "year_from": filters.year_from,
                         "year_to": filters.year_to, "min_citations": filters.min_citations, "hybrid": hybrid,
                         "rerank": rerank, "recency_weight": float(recency), "citation_weight": float(citation_weight),
                         "model": model_name},
        }
        yield history, "", meta
    except EnvironmentError as e:                # e.g. GEMINI_API_KEY is not set
        history.append({"role": "assistant", "content": f"⚠️ {e}"})
        yield history, "", meta
    except RuntimeError as e:                    # collection missing / index built by another version
        history.append({"role": "assistant", "content":
                        f"⚠️ {e}\n\nJalankan `python main.py collect` dan `python main.py index` terlebih dulu."})
        yield history, "", meta
    except Exception as e:
        log.exception("answering failed")
        history.append({"role": "assistant", "content": f"⚠️ Terjadi kesalahan: {e}"})
        yield history, "", meta


def on_like(meta, evt: gr.LikeData):
    """Store 👍 / 👎 for the answer that was rated."""
    from astro_rag.feedback import log_feedback

    index = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    entry = (meta or {}).get(index)
    if entry is None:
        return
    log_feedback({
        "rating": "up" if evt.liked else "down", "question": entry["question"],
        "standalone_question": entry["standalone"], "answer": entry["answer"],
        "sources": [s.bibcode for s in entry["sources"]], "settings": entry["settings"],
    })
    gr.Info("Terima kasih atas umpan baliknya 🙏")


def make_bibtex(meta):
    """BibTeX of the most recent answer's sources, as a downloadable file."""
    from astro_rag.bibtex import export_bibtex

    if not meta:
        gr.Warning("Belum ada jawaban.")
        return None
    last = meta[max(meta)]
    try:
        text = export_bibtex(cfg.get_ads_token(), [s.bibcode for s in last["sources"]])
    except EnvironmentError as e:
        gr.Warning(str(e))
        return None
    except Exception as e:
        gr.Warning(f"Gagal mengambil BibTeX dari NASA ADS: {e}")
        return None
    path = os.path.join(tempfile.mkdtemp(), "astro_rag_references.bib")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def build_demo() -> gr.Blocks:
    chatbot_kwargs = {"label": "Percakapan", "height": 520}
    if "type" in inspect.signature(gr.Chatbot.__init__).parameters:     # Gradio 5 needs it; Gradio 6 removed it
        chatbot_kwargs["type"] = "messages"

    with gr.Blocks(title="Research Navigator for Astronomy") as demo:
        gr.Markdown("# 🔭 Research Navigator for Astronomy\n"
                    "Jawaban disusun dari abstrak paper NASA ADS (1950–sekarang) dan selalu disertai sumber. "
                    "Pertanyaan boleh dalam bahasa Indonesia atau Inggris; pertanyaan lanjutan dipahami dari "
                    "percakapan sebelumnya.")
        meta = gr.State({})
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(**chatbot_kwargs)
                box = gr.Textbox(placeholder="Tanyakan sesuatu tentang astronomi...", show_label=False)
                with gr.Row():
                    send = gr.Button("Kirim", variant="primary")
                    clear = gr.Button("🗑️ Hapus percakapan")
                    bib = gr.Button("📥 BibTeX jawaban terakhir")
                bib_file = gr.File(label="BibTeX", visible=False)
                examples = example_questions()
                if examples:
                    gr.Examples(examples=examples, inputs=box, label="💡 Contoh pertanyaan")
            with gr.Column(scale=1, min_width=260):
                gr.Markdown("### ⚙️ Pengaturan")
                n_results = gr.Slider(1, 10, value=5, step=1, label="Jumlah paper rujukan")
                topic = gr.Dropdown(TOPIC_CHOICES, value=ALL_TOPICS, label="Filter topik")
                year_from = gr.Slider(FULL_RANGE[0], FULL_RANGE[1], value=FULL_RANGE[0], step=1, label="Tahun dari")
                year_to = gr.Slider(FULL_RANGE[0], FULL_RANGE[1], value=FULL_RANGE[1], step=1, label="Tahun hingga")
                hybrid = gr.Checkbox(True, label="Hybrid (semantik + BM25)")
                rerank = gr.Checkbox(True, label="Reranker")
                follow_up = gr.Checkbox(True, label="Pertanyaan lanjutan",
                                        info="Tulis ulang pertanyaan lanjutan dari percakapan (1 panggilan Gemini tambahan).")
                with gr.Accordion("⚖️ Pembobotan", open=False):
                    recency = gr.Slider(0, 1, value=0, step=0.05, label="Bobot kebaruan")
                    citation_weight = gr.Slider(0, 1, value=0, step=0.05, label="Bobot sitasi")
                    min_citations = gr.Number(value=0, precision=0, minimum=0, label="Minimum sitasi")
                model_name = gr.Textbox(value=cfg.GEMINI_MODEL, label="Model Gemini")

        settings = [n_results, topic, year_from, year_to, recency, citation_weight, min_citations,
                    hybrid, rerank, follow_up, model_name]
        outputs = [chatbot, box, meta]
        box.submit(submit, [box, chatbot, meta, *settings], outputs)
        send.click(submit, [box, chatbot, meta, *settings], outputs)
        clear.click(lambda: ([], "", {}, None), None, [chatbot, box, meta, bib_file])
        bib.click(make_bibtex, meta, bib_file).then(lambda f: gr.File(visible=f is not None), bib_file, bib_file)
        chatbot.like(on_like, meta, None)
    return demo


demo = build_demo()


def _auth():
    password = os.getenv("APP_PASSWORD")
    if not password:
        return None
    return lambda username, entered: hmac.compare_digest(str(entered).encode(), password.encode())


if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")), auth=_auth())
