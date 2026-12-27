import json

import pytest

from llmlab.core import FakeLLM, TracedLLM, Tracer
from llmlab.core.jsonutil import extract_json
from llmlab.core.text import token_f1, tokenize


def test_extract_json_handles_fences_prose_and_trailing_commas():
    assert extract_json('```json\n{"a": 1,}\n```') == {"a": 1}
    assert extract_json('Sure! Here you go: {"score": 4, "reason": "ok"} hope that helps') == {"score": 4, "reason": "ok"}
    assert extract_json('result: [1, 2, 3,]') == [1, 2, 3]
    assert extract_json('{"a": "brace } inside"}') == {"a": "brace } inside"}


def test_extract_json_raises_on_garbage():
    with pytest.raises(ValueError):
        extract_json("no json here at all")


def test_tokenize_stems_plurals_and_drops_stopwords():
    assert tokenize("The Payments teams own services", drop_stop=True) == ["payment", "team", "own", "service"]


def test_token_f1_ignores_citations_and_is_bounded():
    assert token_f1("20 days of PTO [1]", "20 days of PTO") == 1.0
    assert token_f1("completely unrelated words", "20 days of PTO") == 0.0


def test_fake_llm_is_deterministic():
    msgs = [{"role": "user", "content": "Question: how many days of pto?\n\nContexts:\n[1] Employees accrue 20 days of PTO per year."}]
    a = FakeLLM().complete(msgs, task="rag_answer").text
    b = FakeLLM().complete(msgs, task="rag_answer").text
    assert a == b and "[1]" in a


def test_tracer_records_llm_calls_spans_and_errors(tmp_path):
    path = tmp_path / "trace.jsonl"
    tracer = Tracer(str(path))
    llm = TracedLLM(FakeLLM(), tracer)
    llm.complete([{"role": "user", "content": "hi"}], task="chat")
    with pytest.raises(RuntimeError):
        with tracer.span("boom"):
            raise RuntimeError("x")
    s = tracer.summary()
    assert s["llm_calls"] == 1 and s["by_task"]["chat"]["calls"] == 1
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert lines[0]["kind"] == "llm"
    assert lines[1]["kind"] == "span" and "RuntimeError" in lines[1]["error"]
