"""Provider router.

dev profile  -> Google Gemini (free key, used privately for development and evaluation)
demo profile -> Groq (free key, used by the shared Streamlit demo), rotating across several
                models because each model has its own small free quota.

Every agent calls `llm.invoke(role, messages, tools)` and never touches a provider directly,
so switching provider is a configuration change.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any, Protocol

from langchain_core.messages import AIMessage, BaseMessage

from .config import SETTINGS, Settings

# Which Groq model each role tries first (index into SETTINGS.groq_models).
# Verification and drafting get the strongest model; short tasks get the small one.
# The judge starts on the third model (Qwen), a different family from the GPT-OSS models that
# write the answers, to reduce the bias of a model grading its own output.
GROQ_ROLE_PRIMARY = {"search": 1, "read": 0, "verify": 0, "write": 1, "baseline": 1, "judge": 2}


class Cache(Protocol):
    def get(self, key: str) -> dict | None: ...
    def put(self, key: str, value: dict) -> None: ...


def text_of(msg: AIMessage) -> str:
    """Message content as plain text (some providers return a list of parts)."""
    content = msg.content
    if not isinstance(content, str):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and p.get("type") == "text":
                parts.append(p.get("text", ""))
        content = "".join(parts)
    return re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()


def _groq_reasoning(model: str) -> dict:
    """Keep reasoning short: reasoning tokens count against Groq's 8K tokens-per-minute limit."""
    if "gpt-oss" in model:
        return {"reasoning_effort": "low"}
    if "qwen" in model:
        return {"reasoning_effort": "none"}
    return {}


def _is_daily_limit(e: Exception) -> bool:
    s = str(e).lower()
    return "per day" in s or "(rpd)" in s or "(tpd)" in s


def _retry_after(e: Exception) -> float:
    """Groq says e.g. 'Please try again in 1m2.5s' or 'in 7.3s'."""
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(e))
    if not m:
        return 10.0
    return int(m.group(1) or 0) * 60 + float(m.group(2)) + 1


def _is_rate_limit(e: Exception) -> bool:
    """Rate limits and temporary network/server failures: worth waiting and retrying."""
    s = f"{type(e).__name__} {e}".lower()
    return any(k in s for k in ("ratelimit", "rate limit", "resourceexhausted", "resource_exhausted", "429", "quota",
                                "timeout", "timed out", "connecterror", "connection", "503", "502", "500 ",
                                "internalservererror", "serviceunavailable", "overloaded"))


class LLMClient:
    def __init__(self, profile: str | None = None, settings: Settings = SETTINGS, cache: Cache | None = None,
                 patient: bool = False):
        self.settings = settings
        self.profile = profile or settings.profile
        self.cache = cache
        self.patient = patient            # wait out per-minute limits instead of failing (evaluation)
        self.exhausted: set[str] = set()  # models whose daily quota is used up
        self.last_model = ""
        self.last_reasoning = ""     # the model's thinking on the last call, shown in the app
        self.replayed_seconds = 0.0  # original duration of calls answered from the cache
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self._last_call = 0.0
        self._models: list[tuple[str, Any]] = self._build_models()

    # ---------- construction ----------
    def _build_models(self) -> list[tuple[str, Any]]:
        if self.profile == "dev":
            from langchain_google_genai import ChatGoogleGenerativeAI
            if not os.getenv("GOOGLE_API_KEY"):
                raise RuntimeError("GOOGLE_API_KEY is not set (needed for the dev profile). See .env.example.")
            name = self.settings.gemini_model
            extra = {"thinking_budget": 0} if "flash" in name else {}   # no hidden reasoning tokens
            m = ChatGoogleGenerativeAI(model=name, temperature=0, max_retries=1, **extra)
            return [(name, m)]
        if self.profile == "demo":
            from langchain_groq import ChatGroq
            if not os.getenv("GROQ_API_KEY"):
                raise RuntimeError("GROQ_API_KEY is not set (needed for the demo profile). See .env.example.")
            return [(name, ChatGroq(model=name, temperature=0, max_retries=0, **_groq_reasoning(name)))
                    for name in self.settings.groq_models]
        raise ValueError(f"Unknown LLM profile: {self.profile!r} (use 'dev' or 'demo')")

    @property
    def name(self) -> str:
        return "Gemini" if self.profile == "dev" else "Groq"

    def _order(self, role: str) -> list[tuple[str, Any]]:
        if self.profile != "demo":
            return self._models
        start = GROQ_ROLE_PRIMARY.get(role, 0) % len(self._models)
        return self._models[start:] + self._models[:start]

    # ---------- calling ----------
    def invoke(self, role: str, messages: list[BaseMessage], tools: list | None = None) -> AIMessage:
        key = self._cache_key(role, messages, tools)
        if self.cache and (hit := self.cache.get(key)):
            # Count cached calls too, so evaluation numbers reflect the real cost of a run.
            msg = AIMessage(content=hit["content"], tool_calls=hit.get("tool_calls", []),
                            usage_metadata=hit.get("usage") or None)
            self._record(msg)
            self.last_model = hit.get("model", "")
            self.last_reasoning = hit.get("reasoning", "")
            self.replayed_seconds += float(hit.get("seconds", 0.0))
            return msg

        last_err: Exception | None = None
        # Rounds: try every available model once per round. Between rounds, a patient client
        # (the evaluation) waits out per-minute limits; the app gives up after one round.
        rounds = 30 if self.patient else (3 if self.profile == "dev" else 1)
        for rnd in range(rounds):
            wait = 0.0
            for name, model in self._order(role):
                if name in self.exhausted:
                    continue
                self._pace(rnd)
                try:
                    runnable = model.bind_tools(tools) if tools else model
                    started = time.time()
                    msg: AIMessage = runnable.invoke(messages)
                    self._call_seconds = time.time() - started
                except Exception as e:  # noqa: BLE001 - provider SDKs raise many types
                    if not _is_rate_limit(e):
                        raise
                    last_err = e
                    if _is_daily_limit(e):
                        self.exhausted.add(name)
                    else:
                        wait = max(wait, _retry_after(e))
                    continue
                self._record(msg)
                self.last_model = name
                self.last_reasoning = str((msg.additional_kwargs or {}).get("reasoning_content") or "")
                self._store(key, msg)
                return msg
            if len(self.exhausted) == len(self._models):
                raise RuntimeError(f"The daily free {self.name} quota is used up for every model. "
                                   "It resets within 24 hours.") from last_err
            if rnd < rounds - 1 and (self.patient or self.profile == "dev"):
                time.sleep(min(max(wait, 5.0), 60.0))
        raise RuntimeError(f"All {self.name} models are rate-limited right now. Try again in a minute.") from last_err

    def _store(self, key: str, msg: AIMessage) -> None:
        if not self.cache:
            return
        meta = getattr(msg, "usage_metadata", None) or {}
        usage = {k: int(meta.get(k, 0) or 0) for k in ("input_tokens", "output_tokens", "total_tokens")}
        self.cache.put(key, {"content": text_of(msg), "usage": usage, "model": self.last_model, "seconds": round(getattr(self, "_call_seconds", 0.0), 3),
                                  "reasoning": self.last_reasoning, "tool_calls": [
            {"name": t["name"], "args": t["args"], "id": t.get("id") or f"call_{i}"}
            for i, t in enumerate(msg.tool_calls or [])]})

    def _pace(self, attempt: int) -> None:
        if self.profile == "dev":
            wait = self.settings.gemini_min_interval * (1 + 4 * min(attempt, 2)) - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
        self._last_call = time.time()

    def _record(self, msg: AIMessage) -> None:
        self.calls += 1
        meta = getattr(msg, "usage_metadata", None) or {}
        self.input_tokens += int(meta.get("input_tokens", 0) or 0)
        self.output_tokens += int(meta.get("output_tokens", 0) or 0)

    def _cache_key(self, role: str, messages: list[BaseMessage], tools: list | None) -> str:
        payload = {
            "profile": self.profile,
            "models": [n for n, _ in self._models],
            "role": role,
            "messages": [(m.type, m.content) for m in messages],
            "tools": [getattr(t, "name", str(t)) for t in (tools or [])],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    def snapshot(self) -> tuple[int, int, int]:
        return self.calls, self.input_tokens, self.output_tokens
