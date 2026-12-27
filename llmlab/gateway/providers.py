from __future__ import annotations

from typing import Protocol

from ..core.llm import LLM, Completion, LLMError


class Provider(Protocol):
    name: str

    def call(self, messages: list[dict], **kw) -> Completion: ...


class LLMProvider:
    """Adapts any LLM (e.g. GroqLLM) to the gateway's Provider interface."""

    def __init__(self, llm: LLM, name: str | None = None):
        self.llm, self.name = llm, name or llm.name

    def call(self, messages, **kw) -> Completion:
        return self.llm.complete(messages, **kw)


class FakeProvider:
    """Scriptable provider for tests and failure drills.

    ``script`` is consumed one entry per call, then ``default`` repeats. Entries:
      'ok' | 'error:429' | 'error:500' | 'error:400' | 'timeout' | 'text:<anything>'
    """

    def __init__(self, name: str, script: list[str] | None = None, default: str = "ok", reply: str = "hello"):
        self.name, self.script, self.default, self.reply = name, list(script or []), default, reply
        self.calls = 0
        self.seen: list[list[dict]] = []

    def call(self, messages, **kw) -> Completion:
        self.calls += 1
        self.seen.append(messages)
        action = self.script.pop(0) if self.script else self.default
        if action == "timeout":
            raise LLMError("timeout", retryable=True)
        if action.startswith("error:"):
            status = int(action.split(":")[1])
            raise LLMError(f"http {status}", status=status, retryable=status == 429 or status >= 500)
        text = action[5:] if action.startswith("text:") else self.reply
        return Completion(text=text, model=self.name, prompt_tokens=10, completion_tokens=max(1, len(text) // 4))
