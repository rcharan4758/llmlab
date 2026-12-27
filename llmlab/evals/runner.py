"""Run a RAG pipeline over an eval set and aggregate retrieval, answer and judge metrics."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.text import flatten, token_f1
from ..rag.pipeline import RAGPipeline
from .datasets import EvalExample
from .judge import LLMJudge
from .retrieval import mrr, ndcg_at_k, recall_at_k


@dataclass
class EvalReport:
    metrics: dict
    per_example: list[dict] = field(default_factory=list)
    prompt_ref: str = ""
    model: str = ""

    def to_dict(self) -> dict:
        return {"metrics": self.metrics, "prompt_ref": self.prompt_ref, "model": self.model, "per_example": self.per_example}

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def markdown(self) -> str:
        lines = ["| metric | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(self.metrics.items())]
        return "\n".join(lines)


def _mean(xs: list[float]) -> float:
    return round(float(np.mean(xs)), 4) if xs else 0.0


def run_eval(pipeline: RAGPipeline, examples: list[EvalExample], judge: LLMJudge | None = None, k: int | None = None) -> EvalReport:
    k = k or pipeline.k
    rows: list[dict] = []
    for ex in examples:
        t0 = time.perf_counter()
        ctxs = pipeline.retrieve(ex.question, ex.acl)
        ans = pipeline.answer(ex.question, ex.acl, contexts=ctxs)
        ms = (time.perf_counter() - t0) * 1000
        docs = [c.doc_id for c in ctxs]
        row = {
            "id": ex.id, "type": ex.type, "question": ex.question, "reference": ex.reference, "answer": ans.text,
            "answerable": ex.answerable, "refused": ans.refused, "citations": ans.citations,
            "retrieved_docs": docs, "ms": round(ms, 2),
            "context": " ".join(flatten(c.text) for c in ctxs),
        }
        if ex.answerable:
            row.update(recall=recall_at_k(docs, ex.gold_docs, k), mrr=mrr(docs, ex.gold_docs),
                       ndcg=ndcg_at_k(docs, ex.gold_docs, k), f1=token_f1(ans.text, ex.reference))
        if judge:
            jr = judge.score(ex.question, ans.text, row["context"], ex.reference)
            row.update(judge_score=jr.score, judge_reason=jr.reason, judge_parse_failed=jr.parse_failed)
        rows.append(row)

    ans_rows = [r for r in rows if r["answerable"]]
    unans_rows = [r for r in rows if not r["answerable"]]
    metrics = {
        "n": len(rows),
        f"recall@{k}": _mean([r["recall"] for r in ans_rows]),
        "mrr": _mean([r["mrr"] for r in ans_rows]),
        f"ndcg@{k}": _mean([r["ndcg"] for r in ans_rows]),
        "answer_f1": _mean([r["f1"] for r in ans_rows]),
        "citation_rate": _mean([1.0 if r["citations"] else 0.0 for r in ans_rows]),
        "false_refusal_rate": _mean([1.0 if r["refused"] else 0.0 for r in ans_rows]),
        "refusal_accuracy": _mean([1.0 if r["refused"] else 0.0 for r in unans_rows]),
        "latency_ms_mean": _mean([r["ms"] for r in rows]),
    }
    if judge:
        scored = [r["judge_score"] for r in rows if r.get("judge_score") is not None]
        metrics.update(judge_mean=_mean(scored), judge_pass_rate=_mean([1.0 if s >= 4 else 0.0 for s in scored]),
                       judge_parse_failures=sum(1 for r in rows if r.get("judge_parse_failed")))
    prompt_ref = pipeline.prompts.get(pipeline.prompt_name, pipeline.prompt_version).ref
    return EvalReport(metrics, rows, prompt_ref, pipeline.llm.name)
