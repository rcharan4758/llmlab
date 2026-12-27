"""LLM triple extraction with validation. Models return messy JSON; nothing unvalidated enters the graph."""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..core.jsonutil import extract_json
from ..core.llm import LLM
from ..llmops.registry import PromptRegistry


@dataclass(frozen=True)
class Triple:
    subject: str
    relation: str
    object: str
    source: str = ""     # chunk id the fact came from (provenance and access control)

    def sentence(self) -> str:
        return f"{self.subject} {self.relation} {self.object}."


def norm_entity(name: str) -> str:
    s = re.sub(r"\s+", " ", str(name).strip().lower())
    s = re.sub(r"^(the|a|an)\s+", "", s)
    return s.strip(" .,;:")


def extract_triples(llm: LLM, text: str, source: str = "", prompts: PromptRegistry | None = None) -> tuple[list[Triple], bool]:
    """Return (triples, ok). ok=False means the model output could not be parsed at all."""
    prompts = prompts or PromptRegistry()
    messages, _ = prompts.render("extract_triples", text=text)
    comp = llm.complete(messages, task="extract_triples", max_tokens=400, json_mode=False)
    try:
        data = extract_json(comp.text)
    except ValueError:
        return [], False
    if isinstance(data, dict):
        data = data.get("triples", [])
    out: list[Triple] = []
    seen: set[tuple[str, str, str]] = set()
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict):
            continue
        s, r, o = (norm_entity(item.get(k, "")) for k in ("subject", "relation", "object"))
        if not (s and r and o) or s == o or (s, r, o) in seen:
            continue
        seen.add((s, r, o))
        out.append(Triple(s, r, o, source))
    return out, True
