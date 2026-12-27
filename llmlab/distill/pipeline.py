"""Distillation pipeline: a strong teacher labels, a judge filters, the survivors become a student's SFT data.

teacher RAG pipeline -> answers -> reference-free judge (faithfulness to the retrieved context) -> keep >= threshold
-> validate / dedupe / split -> train.jsonl + val.jsonl + rejected.jsonl + manifest.json

The manifest records teacher, judge, thresholds, counts and the dataset hash so a student model can always be traced
back to exactly the data and filters that produced it. Training itself is finetune/lora_sft.py.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from ..evals.judge import LLMJudge
from ..finetune.data import build_sft_examples, dedupe, split, stats, validate_example, write_jsonl
from ..rag.pipeline import RAGPipeline


@dataclass
class DistillResult:
    out_dir: Path
    manifest: dict
    kept: int
    rejected: int


def distill(teacher: RAGPipeline, judge: LLMJudge, questions: list[tuple[str, list[str]] | str], out_dir: str | Path,
            min_score: int = 4, val_ratio: float = 0.1, seed: int = 13) -> DistillResult:
    """questions: plain strings, or (question, acl) pairs."""
    out = Path(out_dir)
    records, rejected = [], []
    for item in questions:
        q, acl = (item, None) if isinstance(item, str) else item
        ans = teacher.answer(q, acl)
        context = " ".join(c.text for c in ans.contexts)
        if ans.refused:
            rejected.append({"question": q, "reason": "teacher refused", "answer": ans.text})
            continue
        jr = judge.score(q, ans.text, context, reference="NOT PROVIDED (judge faithfulness to CONTEXT only)")
        if jr.score is None:
            rejected.append({"question": q, "reason": "judge unparseable", "answer": ans.text})
        elif jr.score < min_score:
            rejected.append({"question": q, "reason": f"judge score {jr.score} < {min_score}", "answer": ans.text, "judge_reason": jr.reason})
        else:
            records.append({"id": f"d{len(records):04d}", "question": q, "answer": ans.text,
                            "contexts": [{"text": c.text, "doc_id": c.doc_id} for c in ans.contexts], "judge_score": jr.score})

    examples = build_sft_examples(records, teacher.prompts, teacher.prompt_name)
    valid = []
    for ex in examples:
        if problems := validate_example(ex):
            rejected.append({"question": ex["messages"][1]["content"][:80], "reason": "invalid example: " + "; ".join(problems)})
        else:
            valid.append(ex)
    unique, dupes = dedupe(valid)
    train, val = split(unique, val_ratio, seed)
    train_hash = write_jsonl(out / "train.jsonl", train)
    val_hash = write_jsonl(out / "val.jsonl", val)
    (out / "rejected.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rejected), encoding="utf-8")

    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "teacher_model": teacher.llm.name, "judge_model": judge.llm.name, "prompt_ref": teacher.prompts.get(teacher.prompt_name, teacher.prompt_version).ref,
        "min_judge_score": min_score, "val_ratio": val_ratio, "seed": seed,
        "counts": {"asked": len(questions), "kept": len(unique), "rejected": len(rejected), "duplicates_removed": dupes,
                   "train": len(train), "val": len(val)},
        "train_sha256": train_hash, "val_sha256": val_hash, "train_stats": stats(train),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return DistillResult(out, manifest, len(unique), len(rejected))
