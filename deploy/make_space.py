"""Assemble a folder that can be uploaded as a Hugging Face Space (Docker SDK).

    python deploy/make_space.py                    # Docker Space with the Streamlit app -> ./space
    python deploy/make_space.py --sdk gradio       # Gradio Space with app_gradio.py (no Docker needed)
    python deploy/make_space.py --out my_space --chroma chroma_db

The folder contains the app code, the Space README (front matter), the requirements (with `chromadb` pinned to
the version that built your index) and your `chroma_db/`; the Docker variant also has a Dockerfile for port 7860.
`.env` and `data/` are never copied. Secrets are set in the Space settings, not in files.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent / "huggingface"

# torch is installed separately in the Dockerfile (CPU build); API / dev-only packages are left out.
RUNTIME_PACKAGES = [
    "requests", "pandas", "numpy", "tqdm", "python-dotenv", "sentence-transformers", "chromadb",
    "langchain-text-splitters", "langchain-core", "google-genai", "streamlit",
]
GRADIO_FALLBACK_VERSION = "6.33.0"      # the version app_gradio.py was tested with
CPU_TORCH_INDEX = "--extra-index-url https://download.pytorch.org/whl/cpu"
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")


def pinned(name: str) -> str:
    """`name==installed_version` for packages whose on-disk formats matter (chromadb), else just `name`."""
    if name != "chromadb":
        return name
    try:
        return f"chromadb=={metadata.version('chromadb')}"
    except metadata.PackageNotFoundError:
        return name


def dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("space"))
    ap.add_argument("--sdk", choices=("docker", "gradio"), default="docker",
                    help="docker: Streamlit app in a Docker Space (default); gradio: app_gradio.py in a Gradio Space")
    ap.add_argument("--chroma", type=Path, default=ROOT / "chroma_db", help="the index built by `main.py index`")
    args = ap.parse_args(argv)

    if not (args.chroma / "chroma.sqlite3").exists():
        print(f"❌ No ChromaDB index at {args.chroma}. Run `python main.py index` first.")
        return 1
    if args.out.exists():
        print(f"❌ {args.out} already exists; remove it or choose another --out.")
        return 1

    args.out.mkdir(parents=True)
    shutil.copytree(ROOT / "astro_rag", args.out / "astro_rag", ignore=IGNORE)
    shutil.copytree(ROOT / "eval", args.out / "eval", ignore=IGNORE)
    shutil.copytree(args.chroma, args.out / "chroma_db", ignore=IGNORE)
    packages = [pinned(p) for p in RUNTIME_PACKAGES]
    if args.sdk == "docker":
        shutil.copy2(ROOT / "app.py", args.out / "app.py")
        shutil.copy2(HERE / "Dockerfile", args.out / "Dockerfile")
        shutil.copy2(HERE / "SPACE_README.md", args.out / "README.md")
        (args.out / ".dockerignore").write_text(".git\n.env\n__pycache__/\n", encoding="utf-8")
        packages = [p for p in packages if p != "streamlit"] + ["streamlit"]
    else:
        # Gradio Space: the platform installs gradio itself (sdk_version) and runs app.py. torch comes from the CPU index.
        shutil.copy2(ROOT / "app_gradio.py", args.out / "app.py")
        try:
            version = metadata.version("gradio")
        except metadata.PackageNotFoundError:
            version = GRADIO_FALLBACK_VERSION
        readme = (HERE / "SPACE_README_GRADIO.md").read_text(encoding="utf-8").replace("{sdk_version}", version)
        (args.out / "README.md").write_text(readme, encoding="utf-8")
        packages = [CPU_TORCH_INDEX, "torch"] + [p for p in packages if p != "streamlit"]
    (args.out / "requirements.txt").write_text("\n".join(packages) + "\n", encoding="utf-8")
    (args.out / ".gitattributes").write_text(
        "chroma_db/** filter=lfs diff=lfs merge=lfs -text\n*.sqlite3 filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8")

    print(f"✅ Space folder ready: {args.out}  (index: {dir_size_mb(args.out / 'chroma_db'):.0f} MB)")
    print(f"Next: create a {'Docker' if args.sdk == 'docker' else 'Gradio'} Space on huggingface.co, set the secrets, then upload this folder (see README).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
