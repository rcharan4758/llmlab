"""A self-healing LLM gateway.

Failure handling, in the order a request meets it:
  rate limit  -> per-API-key token bucket (429 with Retry-After)
  cache       -> identical deterministic requests are served from memory
  breaker     -> a provider that keeps failing is skipped until a cool-down passes, then probed once (half-open)
  retries     -> retryable errors (429/5xx/timeout) back off exponentially with full jitter
  fallback    -> when a provider is exhausted or its breaker is open, the next provider in the chain is tried
  repair      -> when a JSON schema is requested and the output is invalid, the model is shown the error and
                 asked to fix it, up to N times, before falling back to another provider
Clock, sleep and RNG are injectable so every behaviour is testable without waiting.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from ..core.jsonutil import extract_json
from ..core.llm import LLMError
from .providers import Provider
from .schema import validate


class GatewayError(Exception):
    def __init__(self, message: str, status: int = 502, attempts: list | None = None):
        super().__init__(message)
        self.status, self.attempts = status, attempts or []


class RateLimited(Exception):
    def __init__(self, retry_after: float):
        super().__init__(f"rate limited, retry after {retry_after:.1f}s")
        self.retry_after = retry_after


@dataclass
class GatewayConfig:
    max_retries: int = 2             # retries per provider after the first attempt
    base_backoff: float = 0.2
    max_backoff: float = 5.0
    breaker_threshold: int = 3
    breaker_cooldown: float = 30.0
    max_repairs: int = 2
    cache_size: int = 256
    rate_limit_per_min: int | None = None


@dataclass
class GatewayResponse:
    text: str
    provider: str
    cached: bool = False
    repairs: int = 0
    attempts: list[dict] = field(default_factory=list)
    parsed: object = None


class CircuitBreaker:
    def __init__(self, threshold: int, cooldown: float, clock=time.monotonic):
        self.threshold, self.cooldown, self.clock = threshold, cooldown, clock
        self.failures, self.state, self.opened_at = 0, "closed", 0.0

    def allow(self) -> bool:
        if self.state == "open":
            if self.clock() - self.opened_at >= self.cooldown:
                self.state = "half_open"      # let exactly one probe through
                return True
            return False
        return True

    def success(self) -> None:
        self.failures, self.state = 0, "closed"

    def failure(self) -> bool:
        """Record a failure. Returns True when this call tripped the breaker open."""
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.threshold:
            tripped = self.state != "open"
            self.state, self.opened_at = "open", self.clock()
            return tripped
        return False


class _TokenBucket:
    def __init__(self, per_min: int, clock):
        self.capacity, self.rate, self.clock = float(per_min), per_min / 60.0, clock
        self.tokens, self.last = float(per_min), clock()

    def take(self) -> float:
        """Return 0 if a token was taken, else seconds to wait."""
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
        self.last = now
        if self.tokens >= 1:
            self.tokens -= 1
            return 0.0
        return (1 - self.tokens) / self.rate


class Gateway:
    def __init__(self, providers: list[Provider], config: GatewayConfig | None = None, *,
                 clock=time.monotonic, sleep=time.sleep, rng: random.Random | None = None):
        self.providers = providers
        self.cfg = config or GatewayConfig()
        self.clock, self.sleep, self.rng = clock, sleep, rng or random.Random()
        self.breakers = {p.name: CircuitBreaker(self.cfg.breaker_threshold, self.cfg.breaker_cooldown, clock) for p in providers}
        self.cache: OrderedDict[str, GatewayResponse] = OrderedDict()
        self.buckets: dict[str, _TokenBucket] = {}
        self.metrics: dict[str, int] = {k: 0 for k in
                                        ("requests", "cache_hits", "retries", "fallbacks", "repairs", "breaker_trips", "failures", "rate_limited")}
        self.success_by_provider: dict[str, int] = {p.name: 0 for p in providers}

    # -- public ------------------------------------------------------------------------------------------------
    def chat(self, messages: list[dict], *, model: str | None = None, temperature: float = 0.0,
             response_schema: dict | None = None, api_key: str = "anon", **kw) -> GatewayResponse:
        self.metrics["requests"] += 1
        self._rate_limit(api_key)
        key = self._cache_key(messages, model, temperature, response_schema)
        if temperature == 0 and key in self.cache:
            self.metrics["cache_hits"] += 1
            self.cache.move_to_end(key)
            hit = self.cache[key]
            return GatewayResponse(hit.text, hit.provider, cached=True, repairs=hit.repairs, parsed=hit.parsed)

        attempts: list[dict] = []
        for idx, provider in enumerate(self.providers):
            breaker = self.breakers[provider.name]
            if not breaker.allow():
                attempts.append({"provider": provider.name, "outcome": "skipped_breaker_open"})
                continue
            if idx > 0:
                self.metrics["fallbacks"] += 1
            result = self._try_provider(provider, messages, model, temperature, response_schema, attempts, kw)
            if result is not None:
                self.success_by_provider[provider.name] += 1
                if temperature == 0:
                    self.cache[key] = result
                    while len(self.cache) > self.cfg.cache_size:
                        self.cache.popitem(last=False)
                result.attempts = attempts
                return result
        self.metrics["failures"] += 1
        raise GatewayError("all providers failed", 502, attempts)

    def health(self) -> dict:
        return {name: {"state": b.state, "failures": b.failures} for name, b in self.breakers.items()}

    # -- internals ---------------------------------------------------------------------------------------------
    def _rate_limit(self, api_key: str) -> None:
        if not self.cfg.rate_limit_per_min:
            return
        bucket = self.buckets.setdefault(api_key, _TokenBucket(self.cfg.rate_limit_per_min, self.clock))
        wait = bucket.take()
        if wait > 0:
            self.metrics["rate_limited"] += 1
            raise RateLimited(wait)

    @staticmethod
    def _cache_key(messages, model, temperature, schema) -> str:
        blob = json.dumps([messages, model, temperature, schema], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _try_provider(self, provider, messages, model, temperature, schema, attempts, kw) -> GatewayResponse | None:
        breaker = self.breakers[provider.name]
        for attempt in range(self.cfg.max_retries + 1):
            try:
                comp = provider.call(messages, temperature=temperature, **kw)
            except LLMError as e:
                if not e.retryable:   # a client error (400) will fail everywhere; do not retry or punish the provider
                    attempts.append({"provider": provider.name, "outcome": f"fatal:{e.status}"})
                    raise GatewayError(str(e), e.status or 400, attempts) from e
                attempts.append({"provider": provider.name, "outcome": f"retryable:{e.status or 'timeout'}"})
                if breaker.failure():
                    self.metrics["breaker_trips"] += 1
                if breaker.state == "open" or attempt == self.cfg.max_retries:
                    return None
                self.metrics["retries"] += 1
                ceiling = min(self.cfg.max_backoff, self.cfg.base_backoff * 2 ** attempt)
                self.sleep(self.rng.uniform(0, ceiling))     # full jitter avoids thundering herds
                continue

            result = self._finish(provider, messages, comp.text, schema, temperature, kw, attempts)
            if result is None:
                return None   # schema could not be satisfied by this provider: fall back
            breaker.success()
            attempts.append({"provider": provider.name, "outcome": "ok"})
            return result
        return None

    def _finish(self, provider, messages, text, schema, temperature, kw, attempts) -> GatewayResponse | None:
        if not schema:
            return GatewayResponse(text, provider.name)
        convo = list(messages)
        for repairs in range(self.cfg.max_repairs + 1):
            try:
                parsed = extract_json(text)
                err = validate(parsed, schema)
            except ValueError as e:
                parsed, err = None, f"not valid JSON ({e})"
            if err is None:
                return GatewayResponse(text, provider.name, repairs=repairs, parsed=parsed)
            if repairs == self.cfg.max_repairs:
                break
            self.metrics["repairs"] += 1
            convo += [{"role": "assistant", "content": text},
                      {"role": "user", "content": f"Your previous output was invalid: {err}. Return ONLY valid JSON that matches the schema."}]
            try:
                text = provider.call(convo, temperature=temperature, **kw).text
            except LLMError:
                break
        attempts.append({"provider": provider.name, "outcome": "schema_unsatisfied"})
        return None
