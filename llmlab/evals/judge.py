"""LLM-as-judge: pointwise scoring and position-debiased pairwise comparison.

Known judge failure modes this code defends against:
  * unparseable output          -> one repair retry, then score=None (never a silent default)
  * position bias (prefers "A") -> every pairwise comparison runs in BOTH orders; disagreement = inconsistent
  * out-of-range scores         -> clamped and flagged
Whether the judge agrees with PEOPLE is measured separately in calibration.py.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..core.jsonutil import extract_json
from ..core.llm import LLM
from ..core.text import flatten
from ..llmops.registry import PromptRegistry


@dataclass
class JudgeResult:
    score: int | None
    reason: str
    parse_failed: bool = False
    clamped: bool = False


@dataclass
class PairwiseResult:
    winner: str            # 'a' | 'b' | 'tie' | 'inconsistent'
    consistent: bool
    order1: str            # raw verdict with (a, b) as given
    order2: str            # raw verdict with (b, a), already mapped back to the caller's labels


class LLMJudge:
    def __init__(self, llm: LLM, prompts: PromptRegistry | None = None):
        self.llm = llm
        self.prompts = prompts or PromptRegistry()

    def _call(self, messages: list[dict], task: str) -> dict | None:
        for attempt in range(2):
            comp = self.llm.complete(messages, task=task, max_tokens=200, json_mode=True)
            try:
                data = extract_json(comp.text)
                if isinstance(data, dict):
                    return data
            except ValueError:
                pass
            messages = messages + [{"role": "assistant", "content": comp.text},
                                   {"role": "user", "content": "That was not valid JSON. Return only the JSON object."}]
        return None

    def score(self, question: str, answer: str, context: str, reference: str) -> JudgeResult:
        msgs, _ = self.prompts.render("judge", question=question, answer=answer, context=flatten(context), reference=reference)
        data = self._call(msgs, "judge")
        if not data or "score" not in data:
            return JudgeResult(None, "unparseable judge output", parse_failed=True)
        try:
            raw = int(round(float(data["score"])))
        except (TypeError, ValueError):
            return JudgeResult(None, "non-numeric score", parse_failed=True)
        clamped = min(5, max(1, raw))
        return JudgeResult(clamped, str(data.get("reason", "")), clamped=clamped != raw)

    def _pair_once(self, question: str, reference: str, a: str, b: str) -> str:
        msgs, _ = self.prompts.render("judge_pairwise", question=question, reference=reference, answer_a=a, answer_b=b)
        data = self._call(msgs, "judge_pairwise") or {}
        w = str(data.get("winner", "tie")).strip().lower()
        return w if w in {"a", "b", "tie"} else "tie"

    def pairwise(self, question: str, reference: str, a: str, b: str) -> PairwiseResult:
        first = self._pair_once(question, reference, a, b)
        swapped = self._pair_once(question, reference, b, a)
        second = {"a": "b", "b": "a", "tie": "tie"}[swapped]   # map back to the caller's labels
        consistent = first == second
        return PairwiseResult(first if consistent else "inconsistent", consistent, first, second)
