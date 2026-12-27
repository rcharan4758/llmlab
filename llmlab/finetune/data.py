"""Supervised fine-tuning (SFT) data: build, validate, deduplicate, split.

Most fine-tuning failures are data failures, so the gates live here and run before any GPU time is spent:
  * every example is well-formed chat (system, user, assistant) with non-empty turns
  * citations in the target answer must point at contexts that exist in the prompt
  * exact duplicate prompts are removed (they leak between train and validation and inflate scores)
  * the train/validation split is a stable hash of the prompt, so re-running never reshuffles examples across splits
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from ..core.text import flatten
from ..llmops.registry import PromptRegistry


def build_sft_examples(records: list[dict], prompts: PromptRegistry | None = None, prompt_name: str = "rag_answer") -> list[dict]:
    """records: {"question", "contexts": [str|{"text","doc_id"}], "answer"} -> chat-format examples."""
    prompts = prompts or PromptRegistry()
    out = []
    for r in records:
        ctxs = r["contexts"]
        lines = []
        for i, c in enumerate(ctxs, 1):
            text, doc = (c["text"], c.get("doc_id", "")) if isinstance(c, dict) else (c, "")
            lines.append(f"[{i}] {flatten(text)}" + (f" (source: {doc})" if doc else ""))
        messages, prompt = prompts.render(prompt_name, question=r["question"], contexts="\n".join(lines))
        out.append({"messages": messages + [{"role": "assistant", "content": r["answer"].strip()}],
                    "meta": {"prompt_ref": prompt.ref, "n_contexts": len(ctxs), "id": r.get("id", "")}})
    return out


def validate_example(ex: dict) -> list[str]:
    problems = []
    msgs = ex.get("messages", [])
    if [m.get("role") for m in msgs] != ["system", "user", "assistant"]:
        return [f"roles must be system,user,assistant (got {[m.get('role') for m in msgs]})"]
    if any(not str(m.get("content", "")).strip() for m in msgs):
        problems.append("empty message content")
    answer = msgs[2]["content"]
    n = ex.get("meta", {}).get("n_contexts")
    if n is not None:
        bad = [int(c) for c in re.findall(r"\[(\d+)\]", answer) if not 1 <= int(c) <= n]
        if bad:
            problems.append(f"answer cites context(s) {bad} but the prompt has {n}")
    if len(answer) > 2000:
        problems.append("answer longer than 2000 characters")
    return problems


def _key(ex: dict) -> str:
    return hashlib.sha256(ex["messages"][1]["content"].encode()).hexdigest()


def dedupe(examples: list[dict]) -> tuple[list[dict], int]:
    seen, out = set(), []
    for ex in examples:
        k = _key(ex)
        if k not in seen:
            seen.add(k)
            out.append(ex)
    return out, len(examples) - len(out)


def split(examples: list[dict], val_ratio: float = 0.1, seed: int = 13) -> tuple[list[dict], list[dict]]:
    """Deterministic split keyed on the prompt hash (+seed), independent of input order."""
    train, val = [], []
    for ex in examples:
        h = int(hashlib.sha256(f"{seed}:{_key(ex)}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        (val if h < val_ratio else train).append(ex)
    return train, val


def stats(examples: list[dict]) -> dict:
    if not examples:
        return {"n": 0}
    chars = [sum(len(m["content"]) for m in ex["messages"]) for ex in examples]
    return {"n": len(examples), "chars_mean": round(sum(chars) / len(chars), 1), "chars_max": max(chars),
            "approx_tokens_total": sum(chars) // 4}


def write_jsonl(path: str | Path, examples: list[dict]) -> str:
    """Write JSONL and return the sha256 of the file (for the manifest)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(ex, ensure_ascii=False) + "\n" for ex in examples)
    p.write_text(body, encoding="utf-8")
    return hashlib.sha256(body.encode()).hexdigest()
