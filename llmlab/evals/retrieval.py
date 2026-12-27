"""Document-level retrieval metrics. A hit is a retrieved chunk whose document is in the gold set."""
from __future__ import annotations

import math


def _dedupe(seq: list[str]) -> list[str]:
    return list(dict.fromkeys(seq))


def recall_at_k(retrieved_docs: list[str], gold_docs: list[str], k: int) -> float:
    gold = set(gold_docs)
    if not gold:
        return 1.0
    return len(gold & set(_dedupe(retrieved_docs)[:k])) / len(gold)


def mrr(retrieved_docs: list[str], gold_docs: list[str]) -> float:
    gold = set(gold_docs)
    for rank, d in enumerate(_dedupe(retrieved_docs), start=1):
        if d in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_docs: list[str], gold_docs: list[str], k: int) -> float:
    gold = set(gold_docs)
    if not gold:
        return 1.0
    docs = _dedupe(retrieved_docs)[:k]
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(docs) if d in gold)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal else 0.0
