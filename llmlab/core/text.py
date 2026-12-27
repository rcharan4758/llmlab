"""Tiny text utilities shared by retrieval, the fake LLM and the metrics."""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    "a an the of to in on for and or is are was were be been do does did how what who whom which when "
    "where why with by at from as it its this that these those per can will would should may must not no "
    "than then there their they them his her we you your our us if into over under up down out about after "
    "before between i me my".split()
)

_TOKEN = re.compile(r"[a-z0-9]+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def stem(word: str) -> str:
    """Very light plural stripping so 'payments' matches 'payment'."""
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str, drop_stop: bool = False) -> list[str]:
    tokens = [stem(t) for t in _TOKEN.findall(text.lower())]
    if drop_stop:
        stop = {stem(s) for s in STOPWORDS}
        tokens = [t for t in tokens if t not in stop]
    return tokens


def sentences(text: str) -> list[str]:
    parts = [p.strip(" \t-*#>") for p in _SENT_SPLIT.split(text)]
    return [p for p in parts if len(p) > 2]


def flatten(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def strip_citations(text: str) -> str:
    return re.sub(r"\[\d+\]", "", text).strip()


def token_f1(prediction: str, reference: str) -> float:
    p = tokenize(strip_citations(prediction), drop_stop=True)
    r = tokenize(reference, drop_stop=True)
    if not p or not r:
        return 0.0
    common: dict[str, int] = {}
    rc: dict[str, int] = {}
    for t in r:
        rc[t] = rc.get(t, 0) + 1
    overlap = 0
    for t in p:
        if rc.get(t, 0) > common.get(t, 0):
            common[t] = common.get(t, 0) + 1
            overlap += 1
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(r)
    return 2 * precision * recall / (precision + recall)
