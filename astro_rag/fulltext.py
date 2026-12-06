"""Optional full text from arXiv: download PDF -> extract -> clean -> cache as .txt.

Only papers that have an arXiv preprint can be covered (many older or non-open-access papers do not).
Everything is cached per paper, so reruns resume where they stopped and never download twice.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
from tqdm import tqdm

from . import config as cfg

OK, MISSING, ERROR = "ok", "missing", "error"
STATUS_FILE = "_status.json"
USER_AGENT = "astro-rag-research-navigator/1.0 (educational project)"


# ─────────────────────────────────────────────
# arXiv id map (bibcode -> arXiv id)
# ─────────────────────────────────────────────
def load_arxiv_ids(path: Path = cfg.ARXIV_IDS_PATH) -> dict[str, str]:
    """Read the saved bibcode -> arXiv id map ({} if the file does not exist yet)."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_arxiv_ids(mapping: dict[str, str], path: Path = cfg.ARXIV_IDS_PATH) -> None:
    """Persist the bibcode -> arXiv id map."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mapping, ensure_ascii=False, indent=0, sort_keys=True), encoding="utf-8")


# ─────────────────────────────────────────────
# Per-paper cache
# ─────────────────────────────────────────────
def fulltext_path(bibcode: str, directory: Path = cfg.FULLTEXT_DIR) -> Path:
    """Cache file of one paper (the bibcode is percent-encoded: it may contain '&', '/' ...)."""
    return Path(directory) / f"{quote(bibcode, safe='')}.txt"


def load_fulltext(bibcode: str, directory: Path = cfg.FULLTEXT_DIR) -> str:
    """Cached full text of a paper, or "" if it was not downloaded."""
    try:
        return fulltext_path(bibcode, directory).read_text(encoding="utf-8")
    except OSError:
        return ""


def load_status(directory: Path = cfg.FULLTEXT_DIR) -> dict[str, str]:
    """bibcode -> "ok" | "missing" | "error" for every attempted download."""
    try:
        return json.loads((Path(directory) / STATUS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_status(status: dict[str, str], directory: Path) -> None:
    Path(directory).mkdir(parents=True, exist_ok=True)
    (Path(directory) / STATUS_FILE).write_text(json.dumps(status, indent=0, sort_keys=True), encoding="utf-8")


# ─────────────────────────────────────────────
# Text extraction and cleaning
# ─────────────────────────────────────────────
_RE_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_RE_REFERENCES   = re.compile(r"^\s*(?:\d+\.?\s*)?(references|bibliography|literature cited)\s*$",
                              re.IGNORECASE | re.MULTILINE)
_RE_PAGE_NOISE   = re.compile(r"^\s*(?:\d{1,4}|arxiv:\S+.*|page \d+ of \d+)\s*$", re.IGNORECASE)
_RE_MULTI_SPACE  = re.compile(r"[ \t]+")
_RE_SOFT_NEWLINE = re.compile(r"(?<!\n)\n(?!\n)")
_RE_MANY_NEWLINE = re.compile(r"\n{3,}")


def clean_fulltext(raw: str, max_chars: int = cfg.FULLTEXT_MAX_CHARS) -> str:
    """Turn raw PDF text into readable paragraphs.

    - drops the reference list (the last "References" / "Bibliography" heading in the second half)
    - removes page numbers and arXiv stamp lines
    - joins words hyphenated across line breaks ("exo-\\nplanet" -> "exoplanet")
    - merges hard-wrapped lines into paragraphs (blank lines separate paragraphs)
    - truncates to `max_chars` at a paragraph boundary when possible
    """
    if not isinstance(raw, str) or not raw.strip():
        return ""
    text = raw.replace("\r\n", "\n").replace("\x00", "")

    matches = [m for m in _RE_REFERENCES.finditer(text) if m.start() > len(text) * 0.4]
    if matches:
        text = text[:matches[-1].start()]

    lines = [ln for ln in text.split("\n") if not _RE_PAGE_NOISE.match(ln)]
    text = "\n".join(lines)
    text = _RE_HYPHEN_BREAK.sub(r"\1\2", text)
    text = _RE_SOFT_NEWLINE.sub(" ", text)
    text = _RE_MULTI_SPACE.sub(" ", text)
    text = _RE_MANY_NEWLINE.sub("\n\n", text).strip()

    if len(text) > max_chars:
        cut = text.rfind("\n\n", 0, max_chars)
        text = text[: cut if cut > max_chars * 0.5 else max_chars].rstrip()
    return text


def pdf_to_text(pdf_bytes: bytes) -> str:
    """Extract text from PDF bytes with PyMuPDF (preferred) or pypdf (fallback)."""
    try:
        import pymupdf
    except ImportError:
        pymupdf = None
    if pymupdf is not None:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            return "\n".join(page.get_text("text", sort=True) for page in doc)

    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise RuntimeError("Pasang salah satu: `pip install pymupdf` (disarankan) atau `pip install pypdf`.") from e
    import io
    return "\n".join((page.extract_text() or "") for page in PdfReader(io.BytesIO(pdf_bytes)).pages)


def download_pdf(arxiv_id: str, session: requests.Session | None = None) -> bytes | None:
    """Download the PDF of an arXiv paper. Returns None on 404 (no such paper / no PDF)."""
    http = session or requests
    url = cfg.ARXIV_PDF_URL.format(arxiv_id=arxiv_id)
    for attempt in range(1, 4):
        r = http.get(url, headers={"User-Agent": USER_AGENT}, timeout=cfg.ARXIV_TIMEOUT)
        if r.status_code == 404:
            return None
        if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
            time.sleep(5 * attempt)
            continue
        r.raise_for_status()
        return r.content
    return None


# ─────────────────────────────────────────────
# Batch fetch
# ─────────────────────────────────────────────
def select_papers(df: pd.DataFrame, arxiv_ids: dict[str, str], status: dict[str, str],
                  topic: str | None = None, year_from: int | None = None, year_to: int | None = None,
                  retry_failed: bool = False) -> list[tuple[str, str]]:
    """(bibcode, arxiv_id) of papers that still need a download, newest papers first.

    Skips papers without a preprint, those already downloaded, and (unless `retry_failed`)
    those that failed or were not found before.
    """
    work = df.assign(_y=pd.to_numeric(df["year"], errors="coerce").fillna(0))
    if topic:
        work = work[work["topic"] == topic]
    if year_from is not None:
        work = work[work["_y"] >= year_from]
    if year_to is not None:
        work = work[work["_y"] <= year_to]
    work = work.sort_values("_y", ascending=False, kind="stable")

    todo = []
    for bibcode in work["bibcode"]:
        arxiv_id = arxiv_ids.get(bibcode, "")
        state = status.get(bibcode)
        if not arxiv_id or state == OK:
            continue
        if state in (MISSING, ERROR) and not retry_failed:
            continue
        todo.append((bibcode, arxiv_id))
    return todo


def fetch_fulltexts(
    todo: list[tuple[str, str]],
    directory: Path = cfg.FULLTEXT_DIR,
    limit: int | None = None,
    delay: float = cfg.ARXIV_DELAY,
    max_chars: int = cfg.FULLTEXT_MAX_CHARS,
    downloader=download_pdf,
    extractor=pdf_to_text,
) -> dict[str, int]:
    """Download, extract, clean and cache full texts; the status file is updated as it goes (resumable)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    status = load_status(directory)
    if limit is not None:
        todo = todo[:limit]

    counts = {OK: 0, MISSING: 0, ERROR: 0}
    session = requests.Session()
    for bibcode, arxiv_id in tqdm(todo, desc="📄 Full text arXiv", unit="paper"):
        try:
            pdf = downloader(arxiv_id, session)
            if pdf is None:
                state = MISSING
            else:
                text = clean_fulltext(extractor(pdf), max_chars)
                if len(text) < cfg.FULLTEXT_MIN_CHARS:
                    state = MISSING                      # scanned / broken PDF: nothing useful
                else:
                    fulltext_path(bibcode, directory).write_text(text, encoding="utf-8")
                    state = OK
        except Exception as e:
            state = ERROR
            tqdm.write(f"  ❌ {bibcode} (arXiv:{arxiv_id}): {e}")
        status[bibcode] = state
        counts[state] += 1
        _save_status(status, directory)
        time.sleep(delay)
    return counts
