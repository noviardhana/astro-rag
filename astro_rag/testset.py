"""Evaluation test set: questions, reference answers, and how to decide which papers are relevant.

File format (JSON Lines, one object per line), see `eval/testset.jsonl`:

    {"id": "q01", "language": "en", "topic": "cosmology",
     "question": "...", "gold_answer": "...",
     "relevance_terms": [["dark energy"], ["accelerat", "expansion"]],   # AND of OR-groups
     "relevant_bibcodes": ["2019ApJ...876...85R"],                       # optional, overrides the terms
     "year_from": 2022}                                                  # optional search filter

A retrieved paper counts as relevant when its title + retrieved text contains, case-insensitively,
at least one term from EVERY group in `relevance_terms`. If `relevant_bibcodes` is given, only
those papers are relevant (this also enables recall@k).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import config as cfg


@dataclass(frozen=True)
class EvalItem:
    id: str
    question: str
    gold_answer: str
    language: str = "en"
    topic: str = ""
    relevance_terms: tuple[tuple[str, ...], ...] = ()
    relevant_bibcodes: tuple[str, ...] = ()
    year_from: int | None = None
    year_to: int | None = None

    def matches_terms(self, text: str) -> bool:
        """True if `text` satisfies every OR-group of `relevance_terms` (case-insensitive substring)."""
        lowered = text.lower()
        return bool(self.relevance_terms) and all(
            any(term.lower() in lowered for term in group) for group in self.relevance_terms
        )


def _parse_item(raw: dict, line_no: int) -> EvalItem:
    missing = [k for k in ("id", "question", "gold_answer") if not raw.get(k)]
    if missing:
        raise ValueError(f"Baris {line_no}: field wajib hilang: {missing}")
    terms = tuple(tuple(str(t) for t in group) for group in raw.get("relevance_terms", []))
    if any(not group for group in terms):
        raise ValueError(f"Baris {line_no} ({raw['id']}): grup relevance_terms tidak boleh kosong.")
    bibcodes = tuple(str(b) for b in raw.get("relevant_bibcodes", []))
    if not terms and not bibcodes:
        raise ValueError(f"Baris {line_no} ({raw['id']}): isi relevance_terms atau relevant_bibcodes.")
    return EvalItem(
        id=str(raw["id"]), question=raw["question"], gold_answer=raw["gold_answer"],
        language=raw.get("language", "en"), topic=raw.get("topic", ""),
        relevance_terms=terms, relevant_bibcodes=bibcodes,
        year_from=raw.get("year_from"), year_to=raw.get("year_to"),
    )


def load_testset(path: Path = cfg.EVAL_SET_PATH, limit: int | None = None) -> list[EvalItem]:
    """Load and validate the test set. Raises ValueError on malformed or duplicate entries."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Set uji {path} tidak ada.")
    items: list[EvalItem] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"Baris {line_no}: JSON tidak valid ({e}).") from e
        items.append(_parse_item(raw, line_no))
    ids = [i.id for i in items]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"ID duplikat di set uji: {sorted(dupes)}")
    return items[:limit] if limit else items


def example_questions(n_en: int = 4, n_id: int = 2, path: Path = cfg.EVAL_SET_PATH) -> list[str]:
    """A few sample questions (English first, then Indonesian) for the web UI; [] if no test set."""
    try:
        items = load_testset(path)
    except (FileNotFoundError, ValueError):
        return []
    en = [i.question for i in items if i.language == "en"][:n_en]
    idn = [i.question for i in items if i.language == "id"][:n_id]
    return en + idn
