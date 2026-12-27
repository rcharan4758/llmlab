"""Retrieve -> prompt -> answer with citations. The prompt comes from the versioned registry."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..core.llm import LLM
from ..core.text import flatten
from ..llmops.registry import PromptRegistry
from .index import HybridIndex


@dataclass
class Context:
    id: str          # chunk id (what a citation resolves to)
    doc_id: str
    text: str
    kind: str = "chunk"   # 'chunk' | 'graph'


@dataclass
class RAGAnswer:
    question: str
    text: str
    citations: list[str]
    contexts: list[Context]
    refused: bool
    prompt_ref: str
    model: str
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    meta: dict = field(default_factory=dict)


class RAGPipeline:
    def __init__(self, index: HybridIndex, llm: LLM, prompts: PromptRegistry | None = None, k: int = 4,
                 prompt_name: str = "rag_answer", prompt_version: int | str = "latest"):
        self.index, self.llm, self.k = index, llm, k
        self.prompts = prompts or PromptRegistry()
        self.prompt_name, self.prompt_version = prompt_name, prompt_version

    def retrieve(self, question: str, acl=None) -> list[Context]:
        return [Context(h.chunk.id, h.chunk.doc_id, h.chunk.text) for h in self.index.search(question, self.k, acl)]

    def answer(self, question: str, acl=None, contexts: list[Context] | None = None) -> RAGAnswer:
        ctxs = contexts if contexts is not None else self.retrieve(question, acl)
        numbered = "\n".join(f"[{i}] {flatten(c.text)} (source: {c.doc_id})" for i, c in enumerate(ctxs, 1))
        messages, prompt = self.prompts.render(self.prompt_name, self.prompt_version, question=question, contexts=numbered)
        comp = self.llm.complete(messages, task="rag_answer", max_tokens=300)
        used = dict.fromkeys(int(n) for n in re.findall(r"\[(\d+)\]", comp.text))
        cites = list(dict.fromkeys(ctxs[n - 1].id for n in used if 1 <= n <= len(ctxs)))
        refused = comp.text.strip().lower().startswith("i don't know")
        return RAGAnswer(question, comp.text.strip(), cites, ctxs, refused, prompt.ref, comp.model,
                         comp.latency_ms, comp.cost_usd)
