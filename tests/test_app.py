"""Smoke tests for the chat UI (no API key needed: nothing calls a model here)."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
SAVED = Path(APP).parent / "examples" / "saved_runs"


def test_empty_chat_shows_welcome_and_suggestions():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("What would you like to know?" in m.value for m in at.markdown)
    assert len(at.chat_input) == 1
    assert sum(bool(b.key) and b.key.startswith("ex_") for b in at.button) == 4


def test_saved_example_replays_in_chat():
    if not any(SAVED.glob("*.json")):
        return
    at = AppTest.from_file(APP, default_timeout=60).run()
    saved_buttons = [b for b in at.sidebar.button if b.key and b.key.startswith("saved_")]
    saved_buttons[0].click().run()
    assert not at.exception
    assert len(at.chat_message) == 2                       # question + answer
    assert at.status[0].label.startswith("Agent steps")     # collapsed agent trace with a summary
    assert any("saved run" in m.value for m in at.markdown)


def test_new_chat_clears_history():
    if not any(SAVED.glob("*.json")):
        return
    at = AppTest.from_file(APP, default_timeout=60).run()
    [b for b in at.sidebar.button if b.key and b.key.startswith("saved_")][0].click().run()
    at.sidebar.button[0].click().run()
    assert len(at.chat_message) == 0
