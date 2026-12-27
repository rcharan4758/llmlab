"""Multi-agent research assistant: planner -> parallel researchers -> critic -> (follow-up round) -> writer.

Each role is a separate, single-purpose prompt. The researchers use the RAG (or GraphRAG) pipeline as their tool, so
every claim in the report carries a citation back to a chunk id. Guardrails:
  * hard cap on total LLM calls (BudgetExceeded is caught; the writer still runs on what was gathered)
  * hard cap on rounds and on sub-questions; duplicate sub-questions are dropped
  * the critic can request follow-ups only for findings that came back without citations
  * unsupported findings are reported as unsupported, never papered over
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from ..core.jsonutil import extract_json
from ..core.llm import LLM
from ..llmops.registry import PromptRegistry
from ..rag.pipeline import RAGPipeline


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Finding:
    sub: str
    answer: str
    citations: list[str]
    round: int
    refused: bool


@dataclass
class ResearchReport:
    question: str
    plan: list[str]
    findings: list[Finding]
    rounds: int
    report: str
    citations: list[str]
    llm_calls: int
    budget_exhausted: bool = False
    notes: list[str] = field(default_factory=list)


class ResearchAssistant:
    def __init__(self, llm: LLM, rag: RAGPipeline, prompts: PromptRegistry | None = None,
                 max_rounds: int = 2, max_llm_calls: int = 20, max_subquestions: int = 4, workers: int = 4):
        self.llm, self.rag = llm, rag
        self.prompts = prompts or PromptRegistry()
        self.max_rounds, self.max_llm_calls, self.max_sub, self.workers = max_rounds, max_llm_calls, max_subquestions, workers
        self._calls = 0
        self._lock = threading.Lock()

    # -- budget ------------------------------------------------------------------------------------------------
    def _spend(self) -> None:
        with self._lock:
            if self._calls >= self.max_llm_calls:
                raise BudgetExceeded(f"LLM call budget of {self.max_llm_calls} exhausted")
            self._calls += 1

    def _json(self, prompt: str, task: str, **vars) -> dict:
        self._spend()
        messages, _ = self.prompts.render(prompt, **vars)
        text = self.llm.complete(messages, task=task, max_tokens=400, json_mode=True).text
        data = extract_json(text)
        if not isinstance(data, dict):
            raise ValueError(f"{task} returned non-object JSON")
        return data

    # -- roles -------------------------------------------------------------------------------------------------
    def _plan(self, question: str) -> list[str]:
        try:
            subs = self._json("plan", "plan", question=question).get("subquestions", [])
        except ValueError:
            subs = []
        return [s for s in subs if isinstance(s, str) and s.strip()][: self.max_sub] or [question]

    def _research(self, sub: str, rnd: int, acl) -> Finding:
        self._spend()
        a = self.rag.answer(sub, acl)
        return Finding(sub, a.text, a.citations, rnd, a.refused)

    def _critique(self, question: str, findings: list[Finding]) -> dict:
        payload = json.dumps([{"sub": f.sub, "answer": f.answer, "citations": f.citations} for f in findings])
        try:
            return self._json("critique", "critique", question=question, findings=payload)
        except ValueError:
            return {"sufficient": True, "followups": []}    # a broken critic must not block the report

    def _write(self, question: str, findings: list[Finding]) -> str:
        payload = json.dumps([{"sub": f.sub, "answer": f.answer, "citations": f.citations} for f in findings])
        self._spend()
        messages, _ = self.prompts.render("write", question=question, findings=payload)
        return self.llm.complete(messages, task="write", max_tokens=600).text.strip()

    # -- orchestration -----------------------------------------------------------------------------------------
    def run(self, question: str, acl=None) -> ResearchReport:
        self._calls = 0
        notes: list[str] = []
        findings: list[Finding] = []
        exhausted = False
        plan: list[str] = []
        rounds = 0
        try:
            plan = self._plan(question)
            todo, asked = list(plan), {s.lower() for s in plan}
            while todo and rounds < self.max_rounds:
                rounds += 1
                with ThreadPoolExecutor(max_workers=self.workers) as pool:
                    findings += list(pool.map(lambda s: self._research(s, rounds, acl), todo))
                verdict = self._critique(question, findings)
                if verdict.get("sufficient"):
                    break
                todo = []
                for f in verdict.get("followups", []):
                    if isinstance(f, str) and f.lower() not in asked and len(asked) < self.max_sub * 2:
                        asked.add(f.lower())
                        todo.append(f)
                if not todo:
                    notes.append("critic found gaps but proposed no new searches")
        except BudgetExceeded as e:
            exhausted = True
            notes.append(str(e))
        try:
            report = self._write(question, findings) if findings else "No evidence was gathered."
        except BudgetExceeded:
            exhausted = True
            report = "\n".join(f"- {f.sub} {f.answer}" for f in findings) or "No evidence was gathered."
            notes.append("writer skipped: budget exhausted; raw findings returned")
        cites = list(dict.fromkeys(c for f in findings for c in f.citations))
        unsupported = [f.sub for f in findings if not f.citations]
        if unsupported:
            notes.append(f"{len(unsupported)} finding(s) had no supporting citation")
        return ResearchReport(question, plan, findings, rounds, report, cites, self._calls, exhausted, notes)
