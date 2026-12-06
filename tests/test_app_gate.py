from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_password_gate_blocks_until_correct_password(monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "s3cret")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert len(at.text_input) == 1 and len(at.chat_input) == 0        # only the password box is shown

    at.text_input[0].set_value("wrong").run()
    assert at.error and len(at.chat_input) == 0
    assert not at.session_state["authenticated"] if "authenticated" in at.session_state else True


def test_gradio_app_builds_and_scopes_helpers():
    pytest.importorskip("gradio")
    import app_gradio as g

    assert g.build_demo() is not None
    assert g.history_pairs({3: {"question": "q2", "answer": "a2"}, 1: {"question": "q1", "answer": "a1"}}) == [
        ("q1", "a1"), ("q2", "a2")]
    # an empty message must not call the pipeline
    frames = list(g.submit("  ", [], {}, 5, "", 1950, g.FULL_RANGE[1], 0, 0, 0, True, True, True, "m"))
    assert frames == [([], "", {})]


def test_make_space_builds_both_variants(tmp_path):
    import importlib.util
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("make_space", root / "deploy" / "make_space.py")
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    chroma = tmp_path / "chroma"
    chroma.mkdir()
    (chroma / "chroma.sqlite3").write_bytes(b"x")

    assert ms.main(["--out", str(tmp_path / "d"), "--chroma", str(chroma)]) == 0
    d = tmp_path / "d"
    assert (d / "Dockerfile").exists() and "sdk: docker" in (d / "README.md").read_text(encoding="utf-8")
    assert "streamlit" in (d / "requirements.txt").read_text(encoding="utf-8") and not (d / ".env").exists()

    assert ms.main(["--sdk", "gradio", "--out", str(tmp_path / "g"), "--chroma", str(chroma)]) == 0
    g = tmp_path / "g"
    readme = (g / "README.md").read_text(encoding="utf-8")
    assert "sdk: gradio" in readme and "{sdk_version}" not in readme and not (g / "Dockerfile").exists()
    assert "download.pytorch.org/whl/cpu" in (g / "requirements.txt").read_text(encoding="utf-8")
    assert "import gradio" in (g / "app.py").read_text(encoding="utf-8")

    assert ms.main(["--out", str(d), "--chroma", str(chroma)]) == 1          # refuses to overwrite
    assert ms.main(["--out", str(tmp_path / "x"), "--chroma", str(tmp_path / "none")]) == 1
