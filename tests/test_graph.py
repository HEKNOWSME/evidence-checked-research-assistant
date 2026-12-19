from conftest import FakeLLM

from ra.baseline import run_baseline
from ra.config import RunOptions
from ra.graph import Deps, run, stream

Q = "How does QLoRA reduce memory compared with LoRA?"


def test_full_pipeline_supported_claims(memory, embedder, settings):
    llm = FakeLLM("support")
    out = run(Deps(llm, memory, embedder, settings), Q, RunOptions(use_memory=False))
    assert out["papers"] and out["passages"] and out["claims"]
    assert all(c["status"] == "supported" for c in out["claims"])
    assert out["retries"] == 0
    assert out["references"] and out["references"][0]["url"].startswith("https://arxiv.org/abs/")
    assert llm.roles == ["search", "read", "verify", "write"]   # the 4-call budget


def test_retry_loop_is_bounded(memory, embedder, settings):
    llm = FakeLLM("reject")
    out = run(Deps(llm, memory, embedder, settings), Q, RunOptions(use_memory=False))
    assert out["retries"] == settings.max_retries
    assert llm.roles.count("verify") == settings.max_retries + 1
    # Retries reuse the verifier's follow-up query, so search costs no extra LLM call.
    assert llm.roles.count("search") == 1
    assert "could not find evidence" in out["report"].lower()


def test_trace_order(memory, embedder, settings):
    nodes = [n for n, _ in stream(Deps(FakeLLM(), memory, embedder, settings), Q, RunOptions(use_memory=False))]
    assert nodes == ["memory", "search", "read", "verify", "write"]


def test_memory_answers_repeat_question_without_llm(memory, embedder, settings):
    deps = Deps(FakeLLM(), memory, embedder, settings)
    first = run(deps, Q)
    llm2 = FakeLLM()
    second = run(Deps(llm2, memory, embedder, settings), Q)
    assert second["from_memory"] and second["report"] == first["report"]
    assert llm2.calls == 0


def test_no_verifier_ablation(memory, embedder, settings):
    llm = FakeLLM()
    out = run(Deps(llm, memory, embedder, settings), Q, RunOptions(use_verifier=False, use_memory=False))
    assert "verify" not in llm.roles
    assert all(c["status"] == "unchecked" for c in out["claims"])


def test_baseline(memory):
    out = run_baseline(FakeLLM(), "LoRA low-rank adaptation", memory)
    assert "arXiv:2106.09685" in out["report"]
