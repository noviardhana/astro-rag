"""Gabungkan modul astro_rag (tahap 1 s.d. 6). Jalankan dari root proyek:  python refactor.py

Setiap tahap diuji dengan pytest. Jika gagal, tahap itu dibatalkan otomatis.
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

# tahap: (modul tujuan, modul sumber sesuai urutan, deskripsi)
STAGES = {
    "1":  ("config",   ["config", "logging_setup"], "Konfigurasi dan logging."),
    "2a": ("ads",      ["ads_cache", "ads_client"], "Data NASA ADS."),
    "2b": ("ads",      ["ads", "citation_counts", "bibtex"], "Data NASA ADS."),
    "3a": ("indexing", ["preprocessing", "chunking"], "Tahap 2-5: pembersihan s.d. penyimpanan vektor."),
    "3b": ("indexing", ["indexing", "embedding", "vector_store"], "Tahap 2-5: pembersihan s.d. penyimpanan vektor."),
    "4":  ("retrieval",  ["bm25", "reranker", "retrieval"], None),   # None = pakai docstring modul tujuan
    "5":  ("rag",        ["conversation", "citations", "rag"], None),
    "6":  ("evaluation", ["retrieval_eval", "judge", "evaluation"], None),
}


def read(p):
    return p.read_text(encoding="utf-8")


def write(p, text):
    p.write_text(text, encoding="utf-8")


def py_files():
    return [p for p in ROOT.rglob("*.py")
            if not SKIP_DIRS & set(p.relative_to(ROOT).parts) and p.name != "refactor.py"]


def top_names(tree):
    names = set()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                names.update(x.id for x in ast.walk(t) if isinstance(x, ast.Name))
    return names


def is_internal(node):
    return isinstance(node, ast.ImportFrom) and (
        node.level == 1 or (node.module or "").split(".")[0] == "astro_rag")


def submodule(node):
    """'x' untuk `from .x import ..` / `from astro_rag.x import ..`; '' untuk `from . import ..`."""
    mod = node.module or ""
    if node.level:
        return mod
    return mod.partition(".")[2]


def merge(target, sources, title):
    trees = {s: ast.parse(read(PKG / f"{s}.py")) for s in sources}
    names = {s: top_names(t) - {"log"} for s, t in trees.items()}
    seen = {}
    for s, ns in names.items():
        for n in ns:
            if n in seen:
                raise SystemExit(f"Nama ganda '{n}' di {seen[n]} dan {s}; dihentikan.")
            seen[n] = s

    plain, froms, bodies, need_log = [], {}, [], False
    for s in sources:
        text = read(PKG / f"{s}.py")
        lines = text.split("\n")
        drop, aliases, direct = set(), {}, []
        for i, node in enumerate(trees[s].body):
            span = range(node.lineno - 1, node.end_lineno)
            if i == 0 and isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant):
                drop.update(span)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                drop.update(span)
                if isinstance(node, ast.Import):
                    plain += [(a.name, a.asname) for a in node.names]
                    continue
                if is_internal(node):
                    sub = submodule(node)
                    if sub in sources:          # from .x import name -> sudah satu file
                        direct += [a for a in node.names if a.asname]
                        continue
                    if not sub:
                        keep = []
                        for a in node.names:
                            if a.name in sources:
                                aliases[a.asname or a.name] = a.name
                            else:
                                keep.append(a)
                        for a in keep:
                            froms.setdefault((1, None), set()).add((a.name, a.asname))
                        continue
                for a in node.names:
                    froms.setdefault((node.level, node.module), set()).add((a.name, a.asname))
            elif isinstance(node, ast.Assign) and ast.unparse(node) == "log = logging.getLogger(__name__)":
                drop.update(span)
                need_log = True
        body = "\n".join(l for i, l in enumerate(lines) if i not in drop).strip("\n")
        for alias, mod in aliases.items():
            attrs = "|".join(map(re.escape, names[mod]))
            body = re.sub(rf"(?<![\w.]){alias}\.(?=(?:{attrs})\b)", "", body)
        for a in direct:
            body = re.sub(rf"(?<![\w.]){a.asname}\b", a.name, body)
        doc = ast.get_docstring(trees[s])
        if doc and s != target:
            body = "\n".join(f"# {l}".rstrip() for l in doc.split("\n")) + "\n" + body
        bodies.append(f"# ===== {s} " + "=" * 50 + "\n" + body if s != target else body)

    def fmt(a):
        return a[0] + (f" as {a[1]}" if a[1] else "")

    title = title or ast.get_docstring(trees[target])
    head = [f'"""{title}"""', "from __future__ import annotations", ""]
    head += sorted({f"import {fmt(a)}" for a in plain})
    for (level, mod), items in sorted(froms.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
        if mod != "__future__":
            head.append(f"from {'.' * level}{mod or ''} import " + ", ".join(sorted(map(fmt, items))))
    if need_log:
        head += ["", "log = logging.getLogger(__name__)"]
    out = "\n".join(head) + "\n\n\n" + "\n\n\n".join(bodies) + "\n"
    compile(out, f"{target}.py", "exec")
    write(PKG / f"{target}.py", out)
    for s in sources:
        if s != target:
            (PKG / f"{s}.py").unlink()


def rewrite_imports(target, old):
    """Arahkan import lama ke modul baru. Alias lama dipertahankan, jadi isi kode tidak berubah."""
    for path in py_files():
        text = read(path)
        lines = text.split("\n")
        in_pkg = path.parent == PKG
        edits = []
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, ast.ImportFrom) or not is_internal(node) or (node.level and not in_pkg):
                continue
            sub = submodule(node)
            items = [(a.name, a.asname) for a in node.names]
            if sub in old:
                module = (node.module or "").replace(sub, target)
            elif not sub and any(n in old for n, _ in items):
                module = node.module or ""
                items = [(target, a or n) if n in old else (n, a) for n, a in items]
                items = [(n, None if n == a else a) for n, a in items]
                items = list(dict.fromkeys(items))
            else:
                continue
            names = ", ".join(n + (f" as {a}" if a else "") for n, a in items)
            stmt = " " * node.col_offset + f"from {'.' * node.level}{module} import {names}"
            edits.append((node.lineno - 1, node.end_lineno, stmt))
        for start, end, stmt in sorted(edits, reverse=True):
            lines[start:end] = [stmt]
        new = "\n".join(lines)
        for o in old:                       # string seperti monkeypatch("astro_rag.x.y")
            new = re.sub(rf"\bastro_rag\.{o}\b", f"astro_rag.{target}", new)
        if new != text:
            write(path, new)


def tests_pass():
    # cache .pyc lama bisa menipu: nama baru bisa sepanjang nama lama dan ditulis di detik yang sama
    for d in [PKG, *{p.parent for p in py_files()}]:
        shutil.rmtree(d / "__pycache__", ignore_errors=True)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, env=env).returncode == 0


def snapshot():
    return {p: p.read_bytes() for p in py_files()}


def restore(snap):
    for p in py_files():
        if p not in snap:
            p.unlink()
    for p, data in snap.items():
        p.write_bytes(data)


def main():
    if not PKG.is_dir():
        raise SystemExit("Folder astro_rag/ tidak ditemukan. Jalankan dari root proyek.")
    if not tests_pass():
        raise SystemExit("Tes sudah gagal sebelum refactor. Perbaiki dulu.")
    for stage, (target, sources, title) in STAGES.items():
        old = [s for s in sources if s != target]
        if not any((PKG / f"{s}.py").exists() for s in old):
            print(f"Tahap {stage}: sudah selesai, dilewati.")
            continue
        print(f"\n=== Tahap {stage} ===")
        snap = snapshot()
        try:
            merge(target, sources, title)
            rewrite_imports(target, old)
            ok = tests_pass()
        except BaseException:
            restore(snap)
            raise
        if not ok:
            restore(snap)
            raise SystemExit(f"Tahap {stage} gagal dan sudah dibatalkan. Kirim output error di atas.")
    print("\nSelesai s.d. tahap 6. Cek referensi lama di file non-Python:")
    olds = "logging_setup|ads_cache|ads_client|citation_counts\\.py|bibtex\\.py|preprocessing|chunking\\.py|embedding\\.py|vector_store|bm25\\.py|reranker\\.py|conversation\\.py|citations\\.py|retrieval_eval|judge\\.py"
    for p in ROOT.rglob("*"):
        if p.is_file() and not SKIP_DIRS & set(p.parts) and (p.suffix in {".md", ".yml", ".ini", ".toml", ".sh"} or p.name == "Dockerfile"):
            if re.search(olds, p.read_text(encoding="utf-8", errors="ignore")):
                print("  -", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
