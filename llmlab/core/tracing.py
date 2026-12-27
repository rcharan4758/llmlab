"""Structured tracing: every LLM call and pipeline span becomes one JSON line you can query later."""
from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from contextlib import contextmanager

from .llm import LLM, Completion


class Tracer:
    def __init__(self, path: str | None = None):
        self.path = path
        self.events: list[dict] = []
        self._lock = threading.Lock()

    def log(self, kind: str, **attrs) -> None:
        ev = {"ts": round(time.time(), 3), "kind": kind, **attrs}
        with self._lock:
            self.events.append(ev)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(ev) + "\n")

    @contextmanager
    def span(self, name: str, **attrs):
        t0 = time.perf_counter()
        error = None
        try:
            yield
        except Exception as e:  # recorded, then re-raised
            error = repr(e)
            raise
        finally:
            self.log("span", name=name, ms=round((time.perf_counter() - t0) * 1000, 2), error=error, **attrs)

    def summary(self) -> dict:
        by_task: dict[str, dict] = defaultdict(lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "ms": 0.0})
        for ev in self.events:
            if ev["kind"] != "llm":
                continue
            s = by_task[ev["task"]]
            s["calls"] += 1
            s["prompt_tokens"] += ev["prompt_tokens"]
            s["completion_tokens"] += ev["completion_tokens"]
            s["cost_usd"] += ev["cost_usd"]
            s["ms"] += ev["ms"]
        total_calls = sum(s["calls"] for s in by_task.values())
        return {"llm_calls": total_calls, "by_task": dict(by_task),
                "cost_usd": round(sum(s["cost_usd"] for s in by_task.values()), 6)}


class TracedLLM:
    """Wraps any LLM and records each call (task, model, tokens, latency, cost)."""

    def __init__(self, inner: LLM, tracer: Tracer):
        self.inner, self.tracer = inner, tracer
        self.name = inner.name

    def complete(self, messages, *, task="chat", **kw) -> Completion:
        t0 = time.perf_counter()
        c = self.inner.complete(messages, task=task, **kw)
        self.tracer.log("llm", task=task, model=c.model, prompt_tokens=c.prompt_tokens,
                        completion_tokens=c.completion_tokens, cost_usd=c.cost_usd,
                        ms=round((time.perf_counter() - t0) * 1000, 2))
        return c
