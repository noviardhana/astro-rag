"""Streamlit interface for astronomy RAG question answering.

Run (from the project folder, venv active):
    streamlit run app.py

Prerequisite: `python main.py collect` and `python main.py index` have been run before.
"""
from __future__ import annotations

import hmac
import os

import streamlit as st

from astro_rag import config as cfg
from astro_rag.config import setup_logging
from astro_rag.search_types import SearchFilters
from astro_rag.testset import example_questions

setup_logging()

st.set_page_config(page_title="Research Navigator for Astronomy", page_icon="🔭", layout="wide")


def require_password() -> None:
    """Optional access gate: if the APP_PASSWORD environment variable is set, ask for it before showing the app.

    Meant for public deployments (e.g. a Hugging Face Space), because every question spends your Gemini quota.
    """
    expected = os.getenv("APP_PASSWORD")
    if not expected or st.session_state.get("authenticated"):
        return
    st.title("🔭 Research Navigator for Astronomy")
    entered = st.text_input("Kata sandi", type="password")
    if entered:
        if hmac.compare_digest(entered.encode(), expected.encode()):
            st.session_state["authenticated"] = True
            st.rerun()
        st.error("Kata sandi salah.")
    st.stop()


require_password()

ALL_TOPICS = "Semua topik"


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def safe_md(text: str) -> str:
    """Escape '$' so Streamlit does not treat it as LaTeX math."""
    return text.replace("$", r"\$")


def topic_label(key: str) -> str:
    return ALL_TOPICS if key == ALL_TOPICS else key.replace("_", " ").title()


def render_sources(sources) -> None:
    if not sources:
        return
    with st.expander(f"📚 Sumber ({len(sources)} paper)"):
        for i, s in enumerate(sources, 1):
            year = f" ({s.year})" if s.year else ""
            cites = f" · {s.citation_count:,} sitasi" if s.citation_count else ""
            st.markdown(f"**[{i}]** [{safe_md(s.title)}]({s.url}){year} — {safe_md(s.pub)}{cites}  \n`{s.bibcode}`")


def history_pairs(messages: list[dict]) -> list[tuple[str, str]]:
    """Previous (question, answer) pairs, used to rewrite follow-up questions."""
    pairs, question = [], None
    for m in messages:
        if m["role"] == "user":
            question = m["content"]
        elif question is not None:
            pairs.append((question, m["content"]))
            question = None
    return pairs


def render_actions(index: int, msg: dict) -> None:
    """BibTeX export and thumbs up / down for one assistant message."""
    from astro_rag.ads import export_bibtex
    from astro_rag.feedback import log_feedback

    cols = st.columns([2, 1, 1, 6])
    with cols[0]:
        if msg.get("bibtex"):
            st.download_button("⬇️ Unduh .bib", msg["bibtex"], file_name="astro_rag_references.bib",
                               mime="text/plain", key=f"dl_{index}", use_container_width=True)
        elif st.button("📥 BibTeX", key=f"bib_{index}", use_container_width=True,
                       help="Ambil BibTeX paper rujukan dari NASA ADS"):
            try:
                msg["bibtex"] = export_bibtex(cfg.get_ads_token(), [s.bibcode for s in msg["sources"]])
                st.rerun()
            except EnvironmentError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Gagal mengambil BibTeX dari NASA ADS: {e}")
    if msg.get("rating"):
        with cols[1]:
            st.caption("Terima kasih 🙏")
        return
    for col, rating, icon in ((cols[1], "up", "👍"), (cols[2], "down", "👎")):
        with col:
            if st.button(icon, key=f"{rating}_{index}", help="Jawaban membantu" if rating == "up" else "Jawaban kurang tepat"):
                log_feedback({
                    "rating": rating, "question": msg.get("question", ""),
                    "standalone_question": msg.get("standalone"), "answer": msg["content"],
                    "sources": [s.bibcode for s in msg["sources"]], "settings": msg.get("settings", {}),
                })
                msg["rating"] = rating
                st.rerun()



@st.cache_resource(show_spinner="Menyiapkan database RAG...")
def load_collection():
    from huggingface_hub import snapshot_download
    from astro_rag.retrieval import get_bm25_index
    from astro_rag.indexing import get_embed_model
    from astro_rag.pipeline import run_index
    from astro_rag.indexing import CollectionMissing, get_collection

    try:
        collection = get_collection()
        if collection.count() == 0:
            raise CollectionMissing("Koleksi kosong.")
    except CollectionMissing:
        try:
            snapshot_download(
                repo_id="noviardhana/astro-rag-chroma",
                repo_type="dataset",
                local_dir=str(cfg.CHROMA_DIR),      # sesuaikan dengan nama di config.py
                token=os.getenv("HF_TOKEN"),
            )
            # Chroma sudah membuka folder ini sebelum unduhan; buang cache agar file baru terbaca.
            from chromadb.api.client import SharedSystemClient
            from astro_rag import indexing
            indexing._clients.clear()
            SharedSystemClient.clear_system_cache()
            collection = get_collection()
            if collection.count() == 0:
                raise CollectionMissing("Koleksi kosong setelah unduh.")
        except Exception:
            if not cfg.DATASET_PATH.exists():
                raise FileNotFoundError(f"Dataset tidak ditemukan: {cfg.DATASET_PATH}")
            collection = run_index(input_path=cfg.DATASET_PATH, reset=True, update=False)

    get_embed_model()
    get_bm25_index(collection)
    return collection


# ─────────────────────────────────────────────
# Collection
# ─────────────────────────────────────────────
try:
    collection = load_collection()
except Exception as e:
    st.error(f"Koleksi belum siap: {e}")
    st.info("Jalankan di terminal: `python main.py index` "
            "(jalankan `python main.py collect` dulu bila belum punya data).")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Pengaturan")
    n_results = st.slider("Jumlah paper rujukan", min_value=1, max_value=10, value=5)
    selected = st.selectbox("Filter topik", [ALL_TOPICS, *cfg.ASTRONOMY_TOPICS], format_func=topic_label)
    topic = None if selected == ALL_TOPICS else selected

    full_range = (cfg.ADS_START_YEAR, cfg.ADS_END_YEAR)
    year_from, year_to = st.slider("Rentang tahun terbit", min_value=full_range[0],
                                   max_value=full_range[1], value=full_range)
    in_full_range = (year_from, year_to) == full_range      # full range = no year filter

    st.subheader("🔎 Pencarian")
    hybrid = st.checkbox("Hybrid (semantik + BM25)", value=True,
                         help="Menggabungkan pencarian makna dengan pencarian kata kunci (nama objek, istilah).")
    rerank = st.checkbox("Reranker (cross-encoder)", value=True,
                         help="Mengurutkan ulang kandidat agar lebih akurat. Lebih lambat; unduhan model sekali di awal.")
    model_name = st.text_input("Model Gemini", value=cfg.GEMINI_MODEL).strip() or cfg.GEMINI_MODEL

    st.subheader("⚖️ Pembobotan")
    recency_weight = st.slider("Bobot kebaruan", 0.0, 1.0, 0.0, 0.05,
                               help="0 = hanya relevansi. Makin besar, paper baru makin diutamakan.")
    citation_weight = st.slider("Bobot sitasi", 0.0, 1.0, 0.0, 0.05,
                                help="Makin besar, paper yang sering dikutip makin diutamakan. "
                                     "Butuh `python main.py citations` lalu `index` ulang.")
    min_citations = st.number_input("Minimum sitasi", min_value=0, value=0, step=10,
                                    help="Hanya paper dengan sitasi sebanyak ini atau lebih (0 = tanpa batas).")
    follow_up = st.checkbox("Pertanyaan lanjutan", value=True,
                            help="Tulis ulang pertanyaan lanjutan (mis. \"jelaskan lebih lanjut\") menjadi pertanyaan "
                                 "mandiri memakai percakapan sebelumnya. Memakai satu panggilan Gemini tambahan.")

    st.divider()
    st.caption(f"Koleksi **{cfg.COLLECTION_NAME}** · {collection.count():,} chunk")
    if st.button("🔄 Muat ulang koleksi", use_container_width=True,
                 help="Pakai ini setelah menjalankan ulang `python main.py index`"):
        st.cache_resource.clear()
        st.rerun()
    if st.button("🗑️ Hapus percakapan", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("💡 Contoh pertanyaan")
    for i, q in enumerate(example_questions()):
        if st.button(q if len(q) <= 60 else q[:57] + "...", key=f"example_{i}",
                     help=q, use_container_width=True):
            st.session_state.pending = q

filters = SearchFilters(
    topic=topic,
    year_from=None if in_full_range else year_from,
    year_to=None if in_full_range else year_to,
    min_citations=int(min_citations or 0) or None,
)

# ─────────────────────────────────────────────
# Main page
# ─────────────────────────────────────────────
st.title("🔭 Research Navigator for Astronomy")
st.caption(
    f"Jawaban disusun dari abstrak paper NASA ADS ({cfg.ADS_START_YEAR}–sekarang) dan selalu disertai "
    "sumber. Pertanyaan boleh dalam bahasa Indonesia atau Inggris, dan pertanyaan lanjutan "
    "dipahami dari percakapan sebelumnya."
)

if not st.session_state.messages:
    st.info("Ketik pertanyaan di kolom bawah, atau pilih salah satu contoh di sidebar.")

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(safe_md(msg["content"]))
        if msg["role"] == "assistant":
            if msg.get("standalone"):
                st.caption(f"🔁 Dicari sebagai: {safe_md(msg['standalone'])}")
            render_sources(msg.get("sources", []))
            if msg.get("sources"):
                render_actions(i, msg)

prompt = st.chat_input("Tanyakan sesuatu tentang astronomi...") or st.session_state.pop("pending", None)

if prompt:
    with st.chat_message("user"):
        st.markdown(safe_md(prompt))

    with st.chat_message("assistant"):
        try:
            from astro_rag.rag import prepare_rag, stream_gemini

            with st.spinner("Mencari paper relevan..."):
                prepared = prepare_rag(
                    prompt, collection, n_results=n_results, model_name=model_name, filters=filters,
                    hybrid=hybrid, rerank=rerank, recency_weight=recency_weight,
                    citation_weight=citation_weight,
                    history=history_pairs(st.session_state.messages) if follow_up else None,
                )
            if prepared.prompt is None:
                st.warning("Tidak ada paper yang cocok dengan filter saat ini. Coba longgarkan topik atau rentang tahun.")
                st.stop()
            if prepared.standalone_question:
                st.caption(f"🔁 Dicari sebagai: {safe_md(prepared.standalone_question)}")

            pieces: list[str] = []

            def answer_stream():
                for piece in stream_gemini(prepared.prompt, model_name):
                    pieces.append(piece)
                    yield safe_md(piece)

            st.write_stream(answer_stream())
            answer = "".join(pieces)
        except EnvironmentError as e:            # e.g. GEMINI_API_KEY is not set
            st.error(str(e))
            st.stop()
        except Exception as e:
            st.error(f"Terjadi kesalahan: {e}")
            st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({
        "role": "assistant", "content": answer, "sources": prepared.sources, "question": prompt,
        "standalone": prepared.standalone_question,
        "settings": {"n_results": n_results, "topic": topic, "year_from": filters.year_from,
                     "year_to": filters.year_to, "min_citations": filters.min_citations,
                     "hybrid": hybrid, "rerank": rerank, "recency_weight": recency_weight,
                     "citation_weight": citation_weight, "model": model_name},
    })
    st.rerun()