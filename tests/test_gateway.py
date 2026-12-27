import random

import pytest
from fastapi.testclient import TestClient

from llmlab.gateway import FakeProvider, Gateway, GatewayConfig, GatewayError, RateLimited
from llmlab.gateway.app import create_app
from llmlab.gateway.schema import validate

MSG = [{"role": "user", "content": "hi"}]
SCHEMA = {"type": "object", "required": ["answer"], "properties": {"answer": {"type": "string"}}}


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make(providers, clock=None, **cfg):
    clock = clock or Clock()
    sleeps = []
    gw = Gateway(providers, GatewayConfig(**cfg), clock=clock, sleep=sleeps.append, rng=random.Random(1))
    return gw, clock, sleeps


def test_transient_error_is_retried_with_jittered_backoff():
    p = FakeProvider("a", ["error:500", "error:429"])
    gw, _, sleeps = make([p])
    r = gw.chat(MSG)
    assert r.text == "hello" and p.calls == 3 and gw.metrics["retries"] == 2
    assert len(sleeps) == 2 and all(0 <= s <= 5 for s in sleeps)


def test_falls_back_to_second_provider_when_first_keeps_failing():
    a, b = FakeProvider("a", default="error:503"), FakeProvider("b", reply="from b")
    gw, _, _ = make([a, b], max_retries=1, breaker_threshold=10)
    r = gw.chat(MSG)
    assert r.provider == "b" and r.text == "from b" and gw.metrics["fallbacks"] == 1
    assert [x["outcome"] for x in r.attempts] == ["retryable:503", "retryable:503", "ok"]


def test_client_error_400_fails_fast_without_retry_or_fallback():
    a, b = FakeProvider("a", ["error:400"]), FakeProvider("b")
    gw, _, _ = make([a, b])
    with pytest.raises(GatewayError) as e:
        gw.chat(MSG)
    assert e.value.status == 400 and a.calls == 1 and b.calls == 0
    assert gw.breakers["a"].state == "closed"      # a bad request must not count against provider health


def test_circuit_breaker_opens_skips_provider_then_recovers_via_half_open():
    a, b = FakeProvider("a", default="error:500"), FakeProvider("b")
    gw, clock, _ = make([a, b], max_retries=2, breaker_threshold=3, breaker_cooldown=30)
    gw.chat(MSG, temperature=0.5)                  # 3 failures on a -> breaker opens, b serves
    assert gw.breakers["a"].state == "open" and gw.metrics["breaker_trips"] == 1
    calls_before = a.calls
    r = gw.chat(MSG, temperature=0.6)
    assert a.calls == calls_before and r.attempts[0]["outcome"] == "skipped_breaker_open"
    clock.t += 31                                   # cooldown elapsed
    a.default, a.script = "ok", []
    r = gw.chat(MSG, temperature=0.7)               # half-open probe succeeds
    assert r.provider == "a" and gw.breakers["a"].state == "closed"


def test_half_open_probe_failure_reopens_immediately():
    a, b = FakeProvider("a", default="error:500"), FakeProvider("b")
    gw, clock, _ = make([a, b], max_retries=0, breaker_threshold=1, breaker_cooldown=10)
    gw.chat(MSG, temperature=0.1)
    assert gw.breakers["a"].state == "open"
    clock.t += 11
    gw.chat(MSG, temperature=0.2)                   # probe fails
    assert gw.breakers["a"].state == "open"


def test_schema_violation_is_repaired_by_reprompting():
    p = FakeProvider("a", ["text:not json at all", 'text:{"wrong": 1}', 'text:{"answer": "42"}'])
    gw, _, _ = make([p])
    r = gw.chat(MSG, response_schema=SCHEMA)
    assert r.parsed == {"answer": "42"} and r.repairs == 2 and gw.metrics["repairs"] == 2
    assert "invalid" in p.seen[1][-1]["content"]    # the repair prompt tells the model what was wrong


def test_unrepairable_schema_falls_back_to_next_provider():
    a = FakeProvider("a", default="text:garbage")
    b = FakeProvider("b", default='text:{"answer": "ok"}')
    gw, _, _ = make([a, b], max_repairs=1)
    r = gw.chat(MSG, response_schema=SCHEMA)
    assert r.provider == "b" and r.parsed == {"answer": "ok"}


def test_cache_serves_identical_deterministic_requests_only():
    p = FakeProvider("a")
    gw, _, _ = make([p])
    gw.chat(MSG)
    assert gw.chat(MSG).cached and p.calls == 1
    gw.chat(MSG, temperature=0.9)
    gw.chat(MSG, temperature=0.9)
    assert p.calls == 3                              # non-deterministic requests are never cached


def test_rate_limit_is_per_key_and_refills_over_time():
    gw, clock, _ = make([FakeProvider("a")], rate_limit_per_min=2)
    gw.chat(MSG, api_key="k1", temperature=0.1)
    gw.chat(MSG, api_key="k1", temperature=0.2)
    with pytest.raises(RateLimited) as e:
        gw.chat(MSG, api_key="k1", temperature=0.3)
    assert e.value.retry_after > 0
    gw.chat(MSG, api_key="k2", temperature=0.3)      # a different caller is unaffected
    clock.t += 31
    gw.chat(MSG, api_key="k1", temperature=0.4)      # tokens refilled


def test_all_providers_failing_raises_with_full_attempt_trail():
    gw, _, _ = make([FakeProvider("a", default="timeout"), FakeProvider("b", default="error:500")], max_retries=0, breaker_threshold=99)
    with pytest.raises(GatewayError) as e:
        gw.chat(MSG)
    assert e.value.status == 502 and len(e.value.attempts) == 2 and gw.metrics["failures"] == 1


def test_schema_validator():
    assert validate({"answer": "x"}, SCHEMA) is None
    assert "required" in validate({}, SCHEMA)
    assert validate({"answer": 3}, SCHEMA) is not None
    assert validate([1, "a"], {"type": "array", "items": {"type": "integer"}}) is not None


# ---- HTTP layer ----------------------------------------------------------------------------------------------------
def test_http_endpoints():
    gw, _, _ = make([FakeProvider("a", ["error:500"]), FakeProvider("b")], max_retries=0, breaker_threshold=5, rate_limit_per_min=3)
    c = TestClient(create_app(gw))
    body = {"messages": MSG}
    r = c.post("/v1/chat", json=body)
    assert r.status_code == 200 and r.json()["provider"] == "b"
    assert c.get("/health").json()["providers"]["a"]["failures"] == 1
    assert c.get("/metrics").json()["counters"]["fallbacks"] == 1
    assert c.post("/v1/chat", json={"messages": MSG, "response_schema": SCHEMA}).status_code == 502   # "hello" is never valid JSON
    assert c.post("/v1/chat", json={"messages": MSG, "temperature": 0.5}).status_code == 200            # 3rd request: last token
    limited = c.post("/v1/chat", json={"messages": MSG, "temperature": 0.9})
    assert limited.status_code == 429 and "retry-after" in limited.headers


def test_http_maps_client_error_status():
    gw, _, _ = make([FakeProvider("a", ["error:400"])])
    r = TestClient(create_app(gw)).post("/v1/chat", json={"messages": MSG})
    assert r.status_code == 400
