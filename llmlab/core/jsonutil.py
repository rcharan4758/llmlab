"""Tolerant JSON extraction. LLMs wrap JSON in prose and code fences and leave trailing commas."""
from __future__ import annotations

import json
import re
from typing import Any


def _balanced(text: str, start: int) -> str | None:
    opener = text[start]
    closer = "}" if opener == "{" else "]"
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _loads(candidate: str) -> Any:
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return json.loads(re.sub(r",\s*([}\]])", r"\1", candidate))  # trailing commas


def extract_json(text: str) -> Any:
    """Return the first JSON object/array found in ``text`` or raise ValueError."""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        return _loads(t)
    except json.JSONDecodeError:
        pass
    starts = sorted(i for i in (t.find("{"), t.find("[")) if i != -1)
    for s in starts:
        cand = _balanced(t, s)
        if cand is None:
            continue
        try:
            return _loads(cand)
        except json.JSONDecodeError:
            continue
    raise ValueError(f"no valid JSON found in: {text[:80]!r}")
