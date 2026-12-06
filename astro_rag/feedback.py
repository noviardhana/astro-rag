"""Thumbs up / down feedback log (JSON Lines), so answer quality can be tracked from real use."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from . import config as cfg

RATINGS = ("up", "down")


def log_feedback(record: dict, path: Path = cfg.FEEDBACK_PATH) -> dict:
    """Append one feedback record and return it (a UTC `timestamp` is added).

    Expected keys: `rating` ("up" | "down") and `question`; anything else (answer, sources, settings,
    comment) is kept as given.
    """
    if record.get("rating") not in RATINGS:
        raise ValueError(f"rating must be one of {RATINGS}")
    if not str(record.get("question", "")).strip():
        raise ValueError("question is required")
    entry = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def load_feedback(path: Path = cfg.FEEDBACK_PATH) -> list[dict]:
    """All records, oldest first; unreadable lines are skipped ([] if the file does not exist)."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    records = []
    for line in lines:
        try:
            records.append(json.loads(line))
        except ValueError:
            continue
    return records


def summarize_feedback(records: list[dict], recent: int = 5) -> dict:
    """Counts, approval rate and the most recent thumbs-down questions."""
    up = sum(1 for r in records if r.get("rating") == "up")
    down = sum(1 for r in records if r.get("rating") == "down")
    total = up + down
    downs = [r for r in records if r.get("rating") == "down"][-recent:]
    return {
        "total": total, "up": up, "down": down,
        "approval": round(up / total, 3) if total else None,
        "recent_down": [{"timestamp": r.get("timestamp"), "question": r.get("question"),
                         "comment": r.get("comment", "")} for r in reversed(downs)],
    }
