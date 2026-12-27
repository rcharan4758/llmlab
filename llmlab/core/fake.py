"""A deterministic, rule-based stand-in for an LLM.

It exists so the whole lab (RAG, judge, agents, gateway, CI gate) can be tested offline and reproducibly.
It is NOT a language model: scores from it say nothing about real model quality. Use GroqLLM for that.
"""
from __future__ import annotations

import json
import re

from .llm import Completion, Messages
from .text import sentences, strip_citations, tokenize

IDK = "I don't know based on the provided documents."

_REL = r"(?P<r>owns|depends on|reports to|escalates to|uses|manages)"
_TRIPLE = re.compile(
    rf"^(?:The\s+)?(?P<s>[\w\-]+(?:\s+[\w\-]+){{0,3}}?)\s+{_REL}\s+(?:the\s+)?(?P<o>[\w\-]+(?:\s+[\w\-]+){{0,4}}?)\s*[.;]?$"
)


def parse_fields(user: str) -> dict[str, str]:
    """Split 'LABEL: value' blocks (labels are UPPER_CASE at line start) into a dict."""
    out: dict[str, str] = {}
    label, buf = None, []
    for line in user.split("\n"):
        m = re.match(r"^([A-Z][A-Z_]+):\s?(.*)$", line)
        if m:
            if label:
                out[label] = "\n".join(buf).strip()
            label, buf = m.group(1), [m.group(2)]
        elif label:
            buf.append(line)
    if label:
        out[label] = "\n".join(buf).strip()
    return out


class FakeLLM:
    def __init__(self, name: str = "fake-llm", position_bias: bool = False):
        self.name = name
        self.position_bias = position_bias  # when True, pairwise judging favours answer A on near-ties
        self.calls: list[str] = []

    def complete(self, messages: Messages, *, task="chat", temperature=0.0, max_tokens=512, json_mode=False) -> Completion:
        self.calls.append(task)
        user = messages[-1]["content"]
        text = getattr(self, f"_{task}", self._chat)(user)
        pt = sum(len(m["content"]) for m in messages) // 4
        return Completion(text=text, model=self.name, prompt_tokens=pt, completion_tokens=len(text) // 4)

    # -- tasks -------------------------------------------------------------------------------------------------
    def _chat(self, user: str) -> str:
        return "OK"

    def _rag_answer(self, user: str) -> str:
        question = re.search(r"Question:\s*(.*?)\n\s*\n", user + "\n\n", re.S)
        q = set(tokenize(question.group(1) if question else user, drop_stop=True))
        contexts = re.findall(r"^\[(\d+)\]\s*(.+)$", user, re.M)
        cands = []
        for n, ctx in contexts:
            for s in sentences(ctx):
                st = set(tokenize(s, drop_stop=True))
                if st and q:
                    cands.append((len(q & st) / len(q), int(n), s))
        cands.sort(key=lambda c: (-c[0], c[1]))
        chosen: list[tuple[float, int, str]] = []
        used: set[int] = set()
        for score, n, s in cands:
            if score < 0.4 or n in used:
                continue
            if chosen and score < chosen[0][0] - 0.4:
                break
            chosen.append((score, n, s))
            used.add(n)
            if len(chosen) == 2:
                break
        if not chosen:
            return IDK
        return " ".join(f"{s.rstrip('.')}. [{n}]" for _, n, s in chosen)

    _teacher_label = _rag_answer

    def _judge(self, user: str) -> str:
        f = parse_fields(user)
        ans, ctx, ref = f.get("ANSWER", ""), f.get("CONTEXT", ""), f.get("REFERENCE", "")
        refused = ans.lower().startswith("i don't know")
        if ref.strip().upper() == "UNANSWERABLE":
            score, why = (5, "correctly refused") if refused else (1, "answered an unanswerable question")
        elif refused:
            score, why = 1, "refused an answerable question"
        elif ref.strip().upper().startswith("NOT PROVIDED"):
            a = set(tokenize(strip_citations(ans), drop_stop=True))
            c = set(tokenize(ctx, drop_stop=True))
            faith = len(a & c) / max(len(a), 1)
            score, why = max(1, min(5, 1 + round(4 * faith))), f"faithfulness={faith:.2f} (reference-free)"
        else:
            a = set(tokenize(strip_citations(ans), drop_stop=True))
            c = set(tokenize(ctx, drop_stop=True))
            r = set(tokenize(ref, drop_stop=True))
            faith = len(a & c) / max(len(a), 1)
            recall = len(a & r) / max(len(r), 1)
            score = max(1, min(5, 1 + round(4 * (0.5 * faith + 0.5 * recall))))
            why = f"faithfulness={faith:.2f} recall={recall:.2f}"
        return json.dumps({"score": score, "reason": why})

    def _judge_pairwise(self, user: str) -> str:
        f = parse_fields(user)
        ref = set(tokenize(f.get("REFERENCE", ""), drop_stop=True))

        def quality(ans: str) -> float:
            a = set(tokenize(strip_citations(ans), drop_stop=True))
            return len(a & ref) / max(len(ref), 1) - 0.1 * (len(a - ref) / max(len(a), 1))

        qa, qb = quality(f.get("ANSWER_A", "")), quality(f.get("ANSWER_B", ""))
        if abs(qa - qb) < 0.05:
            winner = "A" if self.position_bias else "tie"
        else:
            winner = "A" if qa > qb else "B"
        return json.dumps({"winner": winner, "reason": f"qualityA={qa:.2f} qualityB={qb:.2f}"})

    def _extract_triples(self, user: str) -> str:
        text = parse_fields(user).get("TEXT", user)
        triples = []
        for s in sentences(text):
            m = _TRIPLE.match(s.strip())
            if m:
                triples.append({"subject": m.group("s"), "relation": m.group("r"), "object": m.group("o")})
        return json.dumps(triples)

    def _plan(self, user: str) -> str:
        q = parse_fields(user).get("QUESTION", user).strip().rstrip("?")
        parts = [p.strip() for p in re.split(r"\band also\b|\band\b|;", q) if len(p.split()) >= 3]
        subs = [(p[0].upper() + p[1:] + "?") for p in parts] or [q + "?"]
        return json.dumps({"subquestions": subs[:4]})

    def _critique(self, user: str) -> str:
        findings = json.loads(parse_fields(user).get("FINDINGS", "[]"))
        retried = any(f["sub"].startswith("Find more detail") for f in findings)
        missing = [f["sub"] for f in findings if not f.get("citations")]
        followups = [] if retried else [f"Find more detail about: {m}" for m in missing]
        return json.dumps({"sufficient": not missing, "followups": followups})

    def _write(self, user: str) -> str:
        findings = json.loads(parse_fields(user).get("FINDINGS", "[]"))
        lines = ["## Findings"]
        for f in findings:
            body = f["answer"] if f.get("citations") else "No supporting evidence was found."
            lines.append(f"- {f['sub']} {body}")
        return "\n".join(lines)
