from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EvalExample:
    id: str
    question: str
    reference: str                  # gold answer, or the literal "UNANSWERABLE"
    gold_docs: list[str] = field(default_factory=list)
    answerable: bool = True
    acl: list[str] = field(default_factory=lambda: ["all"])   # groups the simulated caller belongs to
    type: str = "single"            # single | multi | acl | acl_denied | unanswerable


def load_examples(path: str | Path) -> list[EvalExample]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(EvalExample(**json.loads(line)))
    return out
