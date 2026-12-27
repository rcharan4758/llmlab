"""A provenance-aware knowledge graph over networkx, with question-driven neighbourhood expansion."""
from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

from ..core.llm import LLM
from ..core.text import tokenize
from ..llmops.registry import PromptRegistry
from ..rag.chunking import Chunk
from .extract import Triple, extract_triples


class KnowledgeGraph:
    def __init__(self) -> None:
        self.g = nx.MultiDiGraph()
        self.failed_chunks: list[str] = []

    def add(self, t: Triple) -> None:
        if not self.g.has_edge(t.subject, t.object, key=t.relation):
            self.g.add_edge(t.subject, t.object, key=t.relation, relation=t.relation, source=t.source)

    def stats(self) -> dict:
        return {"entities": self.g.number_of_nodes(), "relations": self.g.number_of_edges(),
                "failed_chunks": len(self.failed_chunks)}

    def link(self, question: str) -> list[str]:
        """Entity linking: entities whose token sequence appears contiguously in the question. Longest match wins."""
        q = tokenize(question)
        found: list[tuple[int, str]] = []
        for e in self.g.nodes:
            et = tokenize(e)
            if et and any(q[i : i + len(et)] == et for i in range(len(q) - len(et) + 1)):
                found.append((len(et), e))
        found.sort(key=lambda x: (-x[0], x[1]))
        chosen: list[str] = []
        for _, e in found:
            et = set(tokenize(e))
            if not any(et < set(tokenize(c)) for c in chosen):   # drop entities contained in a longer match
                chosen.append(e)
        return chosen

    def expand(self, question: str, hops: int = 2, max_triples: int = 8) -> list[Triple]:
        """Collect facts within ``hops`` of the entities in the question, ranked by relevance to the question."""
        seeds = self.link(question)
        edges: dict[tuple[str, str, str], tuple[int, Triple]] = {}
        frontier, visited = set(seeds), set(seeds)
        for hop in range(1, hops + 1):
            nxt: set[str] = set()
            for node in frontier:
                for u, v, data in list(self.g.in_edges(node, data=True)) + list(self.g.out_edges(node, data=True)):
                    key = (u, data["relation"], v)
                    edges.setdefault(key, (hop, Triple(u, data["relation"], v, data["source"])))
                    nxt.update(n for n in (u, v) if n not in visited)
            visited |= nxt
            frontier = nxt
        qtok = set(tokenize(question, drop_stop=True))
        ranked = sorted(edges.values(), key=lambda ht: (-len(set(tokenize(ht[1].relation)) & qtok), ht[0], ht[1].sentence()))
        return [t for _, t in ranked[:max_triples]]

    def save(self, path: str | Path) -> None:
        rows = [{"subject": u, "relation": d["relation"], "object": v, "source": d["source"]} for u, v, d in self.g.edges(data=True)]
        Path(path).write_text(json.dumps(rows, indent=2), encoding="utf-8")


def build_graph(llm: LLM, chunks: list[Chunk], prompts: PromptRegistry | None = None) -> KnowledgeGraph:
    kg = KnowledgeGraph()
    prompts = prompts or PromptRegistry()
    for c in chunks:
        triples, ok = extract_triples(llm, c.text, source=c.id, prompts=prompts)
        if not ok:
            kg.failed_chunks.append(c.id)
        for t in triples:
            kg.add(t)
    return kg
