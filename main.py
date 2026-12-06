"""Research Navigator for Astronomy - command line interface.

Examples:
    python main.py collect                                   # 1) fetch NASA ADS data (incremental, cached per window)
    python main.py fulltext --limit 200                      # 1b) optional: arXiv full texts
    python main.py index                                     # 2) clean, chunk, embed, store in ChromaDB
    python main.py index --update --fulltext                 # 2b) add only what is new (+ full texts)
    python main.py search "dark energy" --year-from 2010     # retrieval only (hybrid + reranker)
    python main.py ask "Apa itu energi gelap?"               # RAG question answering (Indonesian or English)
    python main.py ask "..." --recency 0.3 --min-citations 50 --bibtex refs.bib   # favour recent / cited papers
    python main.py citations                                 # fetch ADS citation counts (then re-run index)
    python main.py feedback                                  # summary of 👍/👎 collected by the web app
    python main.py evaluate --mode retrieval                 # fast retrieval metrics, no LLM calls
    python main.py evaluate                                  # full evaluation (retrieval + LLM judge)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from astro_rag import config as cfg
from astro_rag.logging_setup import setup_logging


def _add_retrieval_args(p: argparse.ArgumentParser, with_filters: bool = True) -> None:
    p.add_argument("--no-hybrid", action="store_true", help="matikan BM25 (hanya pencarian semantik)")
    p.add_argument("--no-rerank", action="store_true", help="matikan reranker cross-encoder")
    if with_filters:
        p.add_argument("--topic", choices=list(cfg.ASTRONOMY_TOPICS), default=None)
        p.add_argument("--year-from", type=int, default=None, help="tahun terbit paling awal (inklusif)")
        p.add_argument("--year-to", type=int, default=None, help="tahun terbit paling akhir (inklusif)")
        p.add_argument("--min-citations", type=int, default=None, help="hanya paper dengan sitasi >= N (butuh `citations`)")
        p.add_argument("--recency", type=float, default=0.0, metavar="W",
                       help="bobot kebaruan >= 0 (0 = mati; ~0.3 = condong ke paper baru)")
        p.add_argument("--citation-weight", type=float, default=0.0, metavar="W",
                       help="bobot jumlah sitasi >= 0 (0 = mati; butuh `citations`)")


def _filters(args: argparse.Namespace):
    from astro_rag.search_types import SearchFilters
    try:
        if args.recency < 0 or args.citation_weight < 0:
            raise ValueError("--recency dan --citation-weight tidak boleh negatif.")
        return SearchFilters(topic=args.topic, year_from=args.year_from, year_to=args.year_to,
                             min_citations=args.min_citations)
    except ValueError as e:
        raise SystemExit(f"Error: {e}")


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse parser with all sub-commands."""
    p = argparse.ArgumentParser(prog="astro-rag", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("collect", help="Ambil paper dari NASA ADS (inkremental) dan simpan ke CSV")
    c.add_argument("--start-year", type=int, default=cfg.ADS_START_YEAR)
    c.add_argument("--end-year", type=int, default=cfg.ADS_END_YEAR)
    c.add_argument("--rows-per-period", type=int, default=cfg.ROWS_PER_PERIOD,
                   help="paper per topik per dekade (default: %(default)s)")
    c.add_argument("--output", type=Path, default=cfg.DATASET_PATH)
    c.add_argument("--refresh", action="store_true", help="abaikan cache dan ambil ulang semua window")
    c.add_argument("--cache-dir", type=Path, default=cfg.ADS_CACHE_DIR)

    f = sub.add_parser("fulltext", help="Unduh teks penuh paper dari arXiv (opsional, bisa dilanjutkan)")
    f.add_argument("--input", type=Path, default=cfg.DATASET_PATH)
    f.add_argument("--limit", type=int, default=None, help="maksimum paper yang diunduh pada proses ini")
    f.add_argument("--topic", choices=list(cfg.ASTRONOMY_TOPICS), default=None)
    f.add_argument("--year-from", type=int, default=None)
    f.add_argument("--year-to", type=int, default=None)
    f.add_argument("--delay", type=float, default=cfg.ARXIV_DELAY, help="jeda antar unduhan, detik (default: %(default)s)")
    f.add_argument("--max-chars", type=int, default=cfg.FULLTEXT_MAX_CHARS, help="batas karakter per paper")
    f.add_argument("--retry-failed", action="store_true", help="coba lagi paper yang sebelumnya gagal / tidak ditemukan")

    i = sub.add_parser("index", help="CSV -> bersihkan -> chunk -> embed -> ChromaDB")
    i.add_argument("--input", type=Path, default=cfg.DATASET_PATH)
    i.add_argument("--no-reset", action="store_true",
                   help="jangan hapus koleksi lama (hanya untuk koleksi dengan model embedding yang sama)")
    i.add_argument("--update", action="store_true",
                   help="hanya embed paper/bagian yang belum ada di indeks (implies --no-reset)")
    i.add_argument("--fulltext", action="store_true", help="ikutkan teks penuh arXiv yang sudah diunduh")

    s = sub.add_parser("search", help="Pencarian chunk (tanpa LLM): hybrid + reranker")
    s.add_argument("query")
    s.add_argument("-n", "--n-results", type=int, default=10, help="jumlah chunk yang ditampilkan")
    _add_retrieval_args(s)

    a = sub.add_parser("ask", help="Tanya-jawab RAG (retrieval + Gemini)")
    a.add_argument("question")
    a.add_argument("-n", "--n-results", type=int, default=5, help="jumlah paper rujukan")
    a.add_argument("--bibtex", type=Path, default=None, metavar="FILE",
                   help="simpan BibTeX paper rujukan ke FILE (via NASA ADS)")
    _add_retrieval_args(a)

    k = sub.add_parser("citations", help="Ambil citation_count dari NASA ADS (untuk filter / bobot sitasi)")
    k.add_argument("--input", type=Path, default=cfg.DATASET_PATH)
    k.add_argument("--refresh", action="store_true", help="ambil ulang semua paper (jumlah sitasi berubah seiring waktu)")
    k.add_argument("--no-update-index", action="store_true", help="jangan perbarui chunk yang sudah ada di indeks")

    sub.add_parser("feedback", help="Ringkasan umpan balik 👍/👎 dari aplikasi web")

    e = sub.add_parser("evaluate", help="Evaluasi retrieval dan jawaban (LLM judge) pada set uji")
    e.add_argument("-n", "--n-results", type=int, default=5, help="jumlah paper rujukan per jawaban")
    e.add_argument("--mode", choices=("retrieval", "answer", "all"), default="all",
                   help="retrieval = tanpa LLM (cepat); answer = jawaban + judge; all = keduanya")
    e.add_argument("--testset", type=Path, default=cfg.EVAL_SET_PATH, help="file set uji (JSONL)")
    e.add_argument("--limit", type=int, default=None, help="hanya N pertanyaan pertama (uji cepat)")
    e.add_argument("--no-judge", action="store_true", help="lewati penilaian LLM (faithfulness / relevansi)")
    e.add_argument("--judge-model", default=cfg.JUDGE_MODEL, help="model Gemini untuk judge (default: %(default)s)")
    e.add_argument("--delay", type=float, default=1.0, help="jeda antar pertanyaan, detik")
    e.add_argument("--output", type=Path, default=cfg.EVAL_PATH,
                   help="CSV jawaban; file _retrieval.csv dan _summary.json dibuat di sampingnya")
    _add_retrieval_args(e, with_filters=False)
    return p


def _fmt(hit) -> str:
    parts = []
    if hit.dense_rank is not None:
        parts.append(f"semantik #{hit.dense_rank} ({hit.dense_score:.3f})")
    if hit.bm25_rank is not None:
        parts.append(f"bm25 #{hit.bm25_rank} ({hit.bm25_score:.2f})")
    if hit.rerank_score is not None:
        parts.append(f"rerank {hit.rerank_score:.3f}")
    if hit.final_score is not None:
        parts.append(f"final {hit.final_score:.3f} (kebaruan {hit.recency_score:.2f}, sitasi {hit.authority_score:.2f})")
    return " | ".join(parts)


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns the process exit code."""
    for stream in (sys.stdout, sys.stderr):      # keep emoji safe on Windows consoles / when redirected
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    setup_logging()
    args = build_parser().parse_args(argv)

    if args.command == "collect":
        from astro_rag.pipeline import run_collect
        run_collect(args.rows_per_period, args.start_year, args.end_year, args.output,
                    refresh=args.refresh, cache_dir=args.cache_dir)

    elif args.command == "fulltext":
        from astro_rag.pipeline import run_fulltext
        run_fulltext(args.input, limit=args.limit, topic=args.topic, year_from=args.year_from,
                     year_to=args.year_to, delay=args.delay, max_chars=args.max_chars,
                     retry_failed=args.retry_failed)

    elif args.command == "index":
        from astro_rag.pipeline import run_index
        run_index(args.input, reset=not (args.no_reset or args.update),
                  update=args.update, with_fulltext=args.fulltext)

    elif args.command == "search":
        from astro_rag.retrieval import retrieve
        from astro_rag.vector_store import get_collection
        hits = retrieve(args.query, get_collection(), filters=_filters(args),
                        hybrid=not args.no_hybrid, rerank=not args.no_rerank,
                        recency_weight=args.recency, citation_weight=args.citation_weight)
        if not hits:
            print("⚠️  Tidak ada hasil. Longgarkan filter topik / tahun.")
        for k, h in enumerate(hits[:args.n_results], 1):
            m = h.meta
            preview = h.text[:400] + ("..." if len(h.text) > 400 else "")
            print(f"🔹 [{k}] {m.get('title', 'N/A')} ({m.get('year') or 'n/a'})")
            print(f"   {_fmt(h)}")
            print(f"   Topic: {m.get('topic', 'N/A')} | Bibcode: {m.get('bibcode', 'N/A')} | "
                  f"Section: {m.get('section', 'abstract')} | Citations: {m.get('citation_count', 'n/a')}")
            print(f"   Preview: {preview}\n")

    elif args.command == "ask":
        from astro_rag.rag import generate_answer_with_rag
        from astro_rag.vector_store import get_collection
        result = generate_answer_with_rag(
            args.question, get_collection(), n_results=args.n_results, filters=_filters(args),
            hybrid=not args.no_hybrid, rerank=not args.no_rerank,
            recency_weight=args.recency, citation_weight=args.citation_weight,
        )
        print(result)
        if args.bibtex and result.sources:
            from astro_rag.bibtex import export_bibtex
            bib = export_bibtex(cfg.get_ads_token(), [s.bibcode for s in result.sources])
            args.bibtex.parent.mkdir(parents=True, exist_ok=True)
            args.bibtex.write_text(bib, encoding="utf-8")
            print(f"📚 BibTeX disimpan: {args.bibtex}")

    elif args.command == "citations":
        from astro_rag.pipeline import run_citations
        run_citations(args.input, refresh=args.refresh, update_index=not args.no_update_index)

    elif args.command == "feedback":
        from astro_rag.feedback import load_feedback, summarize_feedback
        s = summarize_feedback(load_feedback())
        if not s["total"]:
            print("Belum ada umpan balik. Jalankan aplikasi web dan beri 👍/👎 pada jawaban.")
        else:
            print(f"Umpan balik: {s['total']} | 👍 {s['up']} | 👎 {s['down']} | persetujuan {s['approval']:.0%}")
            for r in s["recent_down"]:
                print(f"  👎 {r['timestamp']}  {r['question']}" + (f"  — {r['comment']}" if r["comment"] else ""))

    elif args.command == "evaluate":
        from astro_rag.evaluation import run_evaluation
        from astro_rag.vector_store import get_collection
        run_evaluation(get_collection(), mode=args.mode, testset_path=args.testset, limit=args.limit,
                       n_results=args.n_results, hybrid=not args.no_hybrid, rerank=not args.no_rerank,
                       judge=not args.no_judge, judge_model=args.judge_model, delay=args.delay,
                       output=args.output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
