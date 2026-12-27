"""One place that wires corpus -> chunks -> index -> pipelines, used by the CLI, the tests and the examples."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .core.llm import LLM
from .kg.graph import KnowledgeGraph, build_graph
from .kg.graphrag import GraphRAGPipeline
from .llmops.registry import PromptRegistry
from .rag.chunking import Chunk, chunk_document
from .rag.index import HybridIndex
from .rag.loaders import load_corpus
from .rag.pipeline import RAGPipeline

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = ROOT / "data" / "sample_corpus"
DEFAULT_QA = ROOT / "data" / "eval" / "qa.jsonl"


@dataclass
class Stack:
    chunks: list[Chunk]
    index: HybridIndex
    rag: RAGPipeline
    prompts: PromptRegistry
    kg: KnowledgeGraph | None = None
    graphrag: GraphRAGPipeline | None = None


def build_stack(llm: LLM, corpus: str | Path = DEFAULT_CORPUS, k: int = 4, with_graph: bool = False,
                max_chars: int = 450, embedder=None) -> Stack:
    prompts = PromptRegistry()
    chunks = [c for d in load_corpus(corpus) for c in chunk_document(d, max_chars=max_chars)]
    index = HybridIndex(chunks, embedder=embedder)
    stack = Stack(chunks, index, RAGPipeline(index, llm, prompts, k=k), prompts)
    if with_graph:
        stack.kg = build_graph(llm, chunks, prompts)
        stack.graphrag = GraphRAGPipeline(index, llm, stack.kg, prompts, k=k)
    return stack
