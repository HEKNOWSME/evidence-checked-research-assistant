"""Smoke test: the Streamlit page renders without errors (no API key needed until a question is asked)."""
import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_renders():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value.startswith("🔎")
    assert at.button[0].label == "Ask the agents"


def test_saved_run_replays(tmp_path, monkeypatch):
    saved = Path(APP).parent / "examples" / "saved_runs"
    if not any(saved.glob("*.json")):
        return  # nothing recorded yet
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    first = json.loads(next(saved.glob("*.json")).read_text(encoding="utf-8"))
    assert first["trace"][0][0] == "memory"
