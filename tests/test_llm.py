import pytest
from langchain_core.messages import AIMessage, HumanMessage

from ra import llm as llm_mod
from ra.llm import LLMClient, _is_daily_limit, _retry_after


class RateLimitError(Exception):
    pass


class FakeModel:
    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return AIMessage(content="ok")


def client(models, patient):
    c = LLMClient.__new__(LLMClient)
    c.settings, c.profile, c.cache, c.patient = llm_mod.SETTINGS, "demo", None, patient
    c.exhausted, c.last_model, c._last_call = set(), "", 0.0
    c.calls = c.input_tokens = c.output_tokens = 0
    c._models = models
    return c


MINUTE = RateLimitError("429 Rate limit reached on tokens per minute (TPM). Please try again in 0.01s.")
DAY = RateLimitError("429 Rate limit reached on requests per day (RPD). Please try again in 12m3.5s.")


def test_parsing():
    assert _retry_after(DAY) == pytest.approx(12 * 60 + 3.5 + 1)
    assert _is_daily_limit(DAY) and not _is_daily_limit(MINUTE)


def test_rotates_to_next_model(monkeypatch):
    c = client([("a", FakeModel([MINUTE])), ("b", FakeModel([]))], patient=False)
    assert c.invoke("search", [HumanMessage("hi")]).content == "ok"
    assert c.last_model == "b"


def test_patient_client_waits_out_minute_limits(monkeypatch):
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    c = client([("a", FakeModel([MINUTE, MINUTE])), ("b", FakeModel([MINUTE, MINUTE]))], patient=True)
    assert c.invoke("search", [HumanMessage("hi")]).content == "ok"


def test_daily_limit_stops_cleanly(monkeypatch):
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    c = client([("a", FakeModel([DAY])), ("b", FakeModel([DAY]))], patient=True)
    with pytest.raises(RuntimeError, match="daily"):
        c.invoke("search", [HumanMessage("hi")])
