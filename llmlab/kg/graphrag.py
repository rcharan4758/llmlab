"""GraphRAG: add graph-derived facts to hybrid retrieval so multi-hop questions find evidence in several places."""
from __future__ import annotations

from ..core.llm import LLM
from ..llmops.registry import PromptRegistry
from ..rag.index import HybridIndex
from ..rag.pipeline import Context, RAGPipeline
from .graph import KnowledgeGraph


class GraphRAGPipeline(RAGPipeline):
    def __init__(self, index: HybridIndex, llm: LLM, kg: KnowledgeGraph, prompts: PromptRegistry | None = None,
                 k: int = 4, hops: int = 2, max_triples: int = 6, **kw):
        super().__init__(index, llm, prompts, k, **kw)
        self.kg, self.hops, self.max_triples = kg, hops, max_triples

    def graph_contexts(self, question: str, acl=None) -> list[Context]:
        out = []
        for t in self.kg.expand(question, self.hops, self.max_triples):
            # Access control applies to graph facts too: a fact inherits the ACL of the chunk it came from.
            if not self.index.can_see(t.source, acl):
                continue
            out.append(Context(t.source, t.source.split("#")[0], t.sentence(), kind="graph"))
        return out

    def retrieve(self, question: str, acl=None) -> list[Context]:
        graph = self.graph_contexts(question, acl)
        seen = {(c.id, c.text) for c in graph}
        base = [c for c in super().retrieve(question, acl) if (c.id, c.text) not in seen]
        return graph + base   # graph facts first: they are short, precise, and carry the multi-hop links
