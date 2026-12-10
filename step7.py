"""Tahap 7: satukan fungsi duplikat. Jalankan dari root proyek:  python step7.py

Jika pytest gagal, semua perubahan dibatalkan otomatis.
"""
import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
PKG = ROOT / "astro_rag"
SKIP_DIRS = {".git", ".venv", "venv", "env", "__pycache__", "node_modules", "site-packages"}

TO_INT = '''def to_int(value) -> int:
    """Angka metadata (tahun, jumlah sitasi) sebagai int >= 0; 0 jika kosong atau tidak valid."""
    try:
        return max(0, int(float(value or 0)))
    except (TypeError, ValueError, OverflowError):
        return 0


'''

backup = {}


def save(path, text):
    compile(text, str(path), "exec")
    backup.setdefault(path, path.read_bytes())
    path.write_text(text, encoding="utf-8")


def remove_defs(text, names):
    """Hapus fungsi / method bernama `names` (beserta decorator dan baris kosong sesudahnya)."""
    lines = text.split("\n")
    spans = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            end = node.end_lineno
            while end < len(lines) and not lines[end].strip():
                end += 1
            spans.append((start, end))
    for start, end in sorted(spans, reverse=True):
        del lines[start:end]
    return "\n".join(lines)


def replace(text, pattern, new):
    text, n = re.subn(pattern, new, text)
    if not n:
        raise SystemExit(f"Pola tidak ditemukan: {pattern}")
    return text


def add_import(text):
    if re.search(r"^from \.search_types import ", text, re.M):
        return re.sub(r"^(from \.search_types import .+)$", r"\1, to_int", text, count=1, flags=re.M)
    return replace(text, r"(?m)^(from \. import config as cfg)$", r"\1\nfrom .search_types import to_int")


def edit_package():
    path = PKG / "search_types.py"
    text = path.read_text(encoding="utf-8")
    save(path, replace(text, r"(?m)^@dataclass\(frozen=True\)\nclass SearchFilters", lambda m: TO_INT + m.group(0)))

    path = PKG / "retrieval.py"
    text = remove_defs(path.read_text(encoding="utf-8"), {"_year", "_count", "_meta_int"})
    text = replace(text, r"self\._year\(m\)", 'to_int(m.get("year"))')
    text = replace(text, r"self\._count\(m\)", 'to_int(m.get("citation_count"))')
    text = replace(text, r"_meta_int\((h\.meta), (\"\w+\")\)", r"to_int(\1.get(\2))")
    save(path, add_import(text))

    path = PKG / "rag.py"
    text = remove_defs(path.read_text(encoding="utf-8"), {"_year", "_count"})
    text = replace(text, r"(?<![\w.])_year\(m\)", 'to_int(m.get("year"))')
    text = replace(text, r"(?<![\w.])_count\(m\)", 'to_int(m.get("citation_count"))')
    save(path, add_import(text))

    path = PKG / "indexing.py"
    text = remove_defs(path.read_text(encoding="utf-8"), {"_count_int"})
    text = replace(text, r"    try:\n        year = int\(float\(value\)\)\n    except \(TypeError, ValueError\):\n        return 0\n",
                   "    year = to_int(value)\n")
    text = replace(text, r"_count_int\(value\)", "to_int(value)")
    save(path, add_import(text))


def edit_apps():
    """ads_url(s.bibcode) sama persis dengan properti Source.url."""
    for path in ROOT.rglob("app*.py"):
        if SKIP_DIRS & set(path.relative_to(ROOT).parts):
            continue
        text = path.read_text(encoding="utf-8")
        if "def ads_url" not in text:
            continue
        text = remove_defs(text, {"ads_url"})
        text = replace(text, r"ads_url\((\w+)\.bibcode\)", r"\1.url")
        if "ads_url" in text:
            raise SystemExit(f"Masih ada pemakaian ads_url lain di {path}")
        if not re.search(r"\bquote\(", text):
            text = text.replace("from urllib.parse import quote\n", "")
        save(path, text)


def tests_pass():
    for cache in ROOT.rglob("__pycache__"):
        if not SKIP_DIRS - {"__pycache__"} & set(cache.parts):
            shutil.rmtree(cache, ignore_errors=True)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, env=env).returncode == 0


def main():
    if "def to_int" in (PKG / "search_types.py").read_text(encoding="utf-8"):
        raise SystemExit("Tahap 7 sudah diterapkan.")
    ok = False
    try:
        edit_package()
        edit_apps()
        ok = tests_pass()
    finally:
        if not ok:
            for path, data in backup.items():
                path.write_bytes(data)
            print("Tahap 7 dibatalkan.")
    if ok:
        print("Tahap 7 selesai.")


if __name__ == "__main__":
    main()
