"""The one interface every component uses to talk to a model.

Swap providers (Groq, a local OpenAI-compatible server, the offline FakeLLM) without touching callers.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Protocol

Messages = list[dict]


@dataclass
class Completion:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    meta: dict = field(default_factory=dict)


class LLMError(Exception):
    """Raised by providers. ``retryable`` tells the gateway whether another attempt can help."""

    def __init__(self, message: str, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class LLM(Protocol):
    name: str

    def complete(
        self,
        messages: Messages,
        *,
        task: str = "chat",
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_mode: bool = False,
    ) -> Completion: ...


# Approximate USD per 1M tokens (input, output). Prices change: update before trusting cost numbers.
PRICES = {
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
}


class GroqLLM:
    """Groq's OpenAI-compatible chat API. Needs GROQ_API_KEY. Not exercised by the offline tests."""

    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model: str = "llama-3.3-70b-versatile", api_key: str | None = None, timeout: float = 30.0):
        self.name = model
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        self.timeout = timeout
        if not self.api_key:
            raise LLMError("GROQ_API_KEY is not set")

    def complete(self, messages, *, task="chat", temperature=0.0, max_tokens=512, json_mode=False) -> Completion:
        import httpx

        body = {"model": self.name, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        try:
            r = httpx.post(self.URL, json=body, headers={"Authorization": f"Bearer {self.api_key}"}, timeout=self.timeout)
        except httpx.TimeoutException as e:
            raise LLMError(f"timeout: {e}", retryable=True) from e
        except httpx.HTTPError as e:
            raise LLMError(f"network error: {e}", retryable=True) from e
        if r.status_code != 200:
            raise LLMError(f"groq http {r.status_code}: {r.text[:200]}", status=r.status_code,
                           retryable=r.status_code == 429 or r.status_code >= 500)
        data = r.json()
        usage = data.get("usage", {})
        pt, ct = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        pin, pout = PRICES.get(self.name, (0.0, 0.0))
        return Completion(
            text=data["choices"][0]["message"]["content"], model=self.name, prompt_tokens=pt, completion_tokens=ct,
            latency_ms=(time.perf_counter() - t0) * 1000, cost_usd=(pt * pin + ct * pout) / 1_000_000,
        )


def make_llm(kind: str | None = None, model: str | None = None) -> LLM:
    """kind: 'groq' | 'fake'. Defaults to LLMLAB_LLM, else groq when a key exists, else fake."""
    from .fake import FakeLLM

    kind = kind or os.environ.get("LLMLAB_LLM") or ("groq" if os.environ.get("GROQ_API_KEY") else "fake")
    if kind == "fake":
        return FakeLLM()
    if kind == "groq":
        return GroqLLM(model or "llama-3.3-70b-versatile")
    raise ValueError(f"unknown LLM kind: {kind}")
