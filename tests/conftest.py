"""Offline test fixtures: a scripted fake LLM, a tiny hashing embedder and fake arXiv/PDF tools.
The tests never call a real API, so they are free and fast."""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ra.config import Settings  # noqa: E402
from ra.memory import Memory  # noqa: E402
from ra.tools import arxiv_client, pdf  # noqa: E402

PAPERS = {
    "2106.09685": ("LoRA: Low-Rank Adaptation of Large Language Models",
                   "LoRA freezes the pretrained weights and injects trainable low-rank matrices into each layer. "
                   "This reduces the number of trainable parameters by 10,000 times. "
                   "LoRA adds no additional inference latency."),
    "2305.14314": ("QLoRA: Efficient Finetuning of Quantized LLMs",
                   "QLoRA backpropagates gradients through a frozen 4-bit quantized model into LoRA adapters. "
                   "It introduces the NF4 data type and double quantization. "
                   "QLoRA can finetune a 65B model on a single 48GB GPU."),
    "1706.03762": ("Attention Is All You Need",
                   "The Transformer is based solely on attention mechanisms. "
                   "It dispenses with recurrence and convolutions entirely."),
}


class FakeEmbedder:
    dim = 128

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


class FakeLLM:
    """Responds by role. `verify_mode` is 'support' or 'reject' (reject forces retries)."""
    name = "Fake"
    profile = "fake"
    last_reasoning = "Fake thinking: pick precise keywords."

    def __init__(self, verify_mode: str = "support"):
        self.verify_mode = verify_mode
        self.calls = self.input_tokens = self.output_tokens = 0
        self.roles: list[str] = []

    def snapshot(self):
        return self.calls, self.input_tokens, self.output_tokens

    def invoke(self, role, messages, tools=None):
        self.calls += 1
        self.input_tokens += 100
        self.output_tokens += 20
        self.roles.append(role)
        user = messages[-1].content
        if role == "search":
            return AIMessage(content="", tool_calls=[
                {"name": "search_arxiv", "args": {"query": "LoRA low-rank"}, "id": "1"},
                {"name": "search_arxiv", "args": {"query": "QLoRA quantized"}, "id": "2"}])
        if role == "read":
            pids = re.findall(r"\[(P\d+)\]", user)
            return AIMessage(content='{"claims": [' + ",".join(
                f'{{"text": "Claim from {p}", "passage_ids": ["{p}"]}}' for p in pids[:3]) + "]}")
        if role == "verify":
            ids = re.findall(r"^(C\d+):", user, flags=re.M)
            passages = dict(re.findall(r"\[(P\d+)\] (.+)", user))
            claim_pid = dict(re.findall(r"^(C\d+):.*\(cites (P\d+)", user, flags=re.M))
            verdicts = []
            for cid in ids:
                if self.verify_mode == "support":
                    quote = passages[claim_pid[cid]].split(". ")[0]
                    verdicts.append(f'{{"claim_id": "{cid}", "status": "supported", "evidence": "{quote}", "reason": "ok"}}')
                else:
                    verdicts.append(f'{{"claim_id": "{cid}", "status": "unsupported", "evidence": "", "reason": "no"}}')
            fq = "" if self.verify_mode == "support" else "attention transformer"
            return AIMessage(content='{"verdicts": [' + ",".join(verdicts) + f'], "follow_up_query": "{fq}"}}')
        if role == "write":
            return AIMessage(content="LoRA trains low-rank adapters [1].")
        if role == "baseline":
            return AIMessage(content="LoRA is efficient [arXiv:2106.09685].")
        if role == "judge":
            return AIMessage(content='{"claims": [{"text": "LoRA trains adapters", "supported": true}, '
                                     '{"text": "It is magic", "supported": false}], "flags_uncertainty": false}')
        return AIMessage(content="{}")


def _fake_search(query, max_results=None, memory=None):
    q = query.lower()
    hits = [pid for pid, (title, abstract) in PAPERS.items()
            if any(w in (title + abstract).lower() for w in q.split())]
    return [{"id": pid, "title": PAPERS[pid][0], "authors": ["A. Author"], "published": "2021-01-01",
             "summary": PAPERS[pid][1], "pdf_url": f"https://arxiv.org/pdf/{pid}"} for pid in hits[: (max_results or 4)]]


def _fake_download(url, max_pages=None):
    pid = url.rsplit("/", 1)[-1]
    return (PAPERS[pid][1] + " ") * 3


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(arxiv_client, "search", _fake_search)
    monkeypatch.setattr(pdf, "download_text", _fake_download)


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path)


@pytest.fixture
def memory(tmp_path):
    return Memory(tmp_path / "m.sqlite")


@pytest.fixture
def embedder():
    return FakeEmbedder()
