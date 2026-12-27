"""Vercel entrypoint: a read-only demo API over the real llmlab code, running on the offline FakeLLM.

It never calls a paid model. Every response says so, because the point of the demo is the *system* around the model
(retrieval, ACLs, citations, evals, gateway failure handling), not the quality of the model.
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import HTMLResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from llmlab.agents.research import ResearchAssistant  # noqa: E402
from llmlab.core.fake import FakeLLM  # noqa: E402
from llmlab.evals.datasets import load_examples  # noqa: E402
from llmlab.gateway import FakeProvider, Gateway, GatewayConfig, GatewayError  # noqa: E402
from llmlab.stack import DEFAULT_QA, build_stack  # noqa: E402

NOTICE = "Demo mode: answers come from a deterministic offline stand-in model, not a real LLM."
app = FastAPI(title="llmlab demo")
_llm = FakeLLM()
_stack = build_stack(_llm, k=4, with_graph=True)
_EXAMPLES = {e.id: e for e in load_examples(DEFAULT_QA)}
ROLES = {"employee": ["all"], "engineer": ["all", "engineering"], "hr": ["all", "hr"]}


class Ask(BaseModel):
    question: str
    role: str = "employee"
    graph: bool = False


def _acl(role: str):
    if role not in ROLES:
        raise HTTPException(400, f"role must be one of {list(ROLES)}")
    return ROLES[role]


def _ctx(c):
    return {"id": c.id, "doc": c.doc_id, "kind": c.kind, "text": c.text}


@app.get("/", response_class=HTMLResponse)
def home():
    return (ROOT / "public" / "index.html").read_text(encoding="utf-8")


@app.get("/api/info")
def info():
    docs = sorted({c.doc_id for c in _stack.chunks})
    return {"notice": NOTICE, "roles": ROLES, "documents": docs, "chunks": len(_stack.chunks),
            "graph": _stack.kg.stats(), "examples": [e.question for e in _EXAMPLES.values()][:30]}


@app.post("/api/ask")
def ask(req: Ask):
    if not req.question.strip() or len(req.question) > 300:
        raise HTTPException(400, "question must be 1-300 characters")
    pipe = _stack.graphrag if req.graph else _stack.rag
    a = pipe.answer(req.question, _acl(req.role))
    return {"notice": NOTICE, "answer": a.text, "refused": a.refused, "citations": a.citations,
            "contexts": [_ctx(c) for c in a.contexts], "prompt": a.prompt_ref, "latency_ms": round(a.latency_ms, 2)}


@app.post("/api/research")
def research(req: Ask):
    if not req.question.strip() or len(req.question) > 300:
        raise HTTPException(400, "question must be 1-300 characters")
    r = ResearchAssistant(_llm, _stack.graphrag if req.graph else _stack.rag, max_llm_calls=12).run(req.question, _acl(req.role))
    return {"notice": NOTICE, "plan": r.plan, "rounds": r.rounds, "llm_calls": r.llm_calls, "report": r.report,
            "citations": r.citations, "notes": r.notes,
            "findings": [{"sub": f.sub, "answer": f.answer, "citations": f.citations, "refused": f.refused} for f in r.findings]}


@app.get("/api/eval")
def eval_baseline():
    data = json.loads((ROOT / "baselines" / "baseline_fake.json").read_text())
    rows = [{"id": r["id"], "type": r.get("type"), "judge": r.get("judge_score"), "refused": r.get("refused"),
             "recall": r.get("recall")} for r in data["per_example"]]
    return {"notice": NOTICE + " These metrics describe the test harness, not a real model.", "metrics": data["metrics"], "rows": rows}


SCENARIOS = {
    "healthy": ([], []),
    "flaky": (["error:500", "error:429"], []),
    "primary_down": (None, []),
    "bad_json": (["text:sorry, here you go: not json", "text:{\"wrong\": 1}"], []),
    "bad_request": (["error:400"], []),
}
SCHEMA = {"type": "object", "required": ["answer"], "properties": {"answer": {"type": "string"}}}


@app.get("/api/gateway")
def gateway_drill(scenario: str = "primary_down"):
    if scenario not in SCENARIOS:
        raise HTTPException(400, f"scenario must be one of {list(SCENARIOS)}")
    t = [0.0]
    script, _ = SCENARIOS[scenario]
    primary = FakeProvider("primary", default="error:500") if script is None else FakeProvider("primary", script, reply='{"answer": "ok"}')
    backup = FakeProvider("backup", reply='{"answer": "from backup"}')
    gw = Gateway([primary, backup], GatewayConfig(max_retries=2, breaker_threshold=3, breaker_cooldown=30),
                 clock=lambda: t[0], sleep=lambda s: None, rng=random.Random(3))
    schema = SCHEMA if scenario == "bad_json" else None
    steps = []
    for i in range(4 if scenario == "primary_down" else 1):
        t[0] += 1
        try:
            r = gw.chat([{"role": "user", "content": f"request {i}"}], temperature=0.5, response_schema=schema)
            steps.append({"request": i + 1, "ok": True, "served_by": r.provider, "repairs": r.repairs, "attempts": r.attempts})
        except GatewayError as e:
            steps.append({"request": i + 1, "ok": False, "status": e.status, "error": str(e), "attempts": e.attempts})
    return {"notice": "Simulated providers with scripted failures; no network calls.", "scenario": scenario,
            "steps": steps, "breakers": gw.health(), "metrics": gw.metrics}
