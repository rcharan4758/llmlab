"""LoRA supervised fine-tuning with Hugging Face TRL + PEFT.

NOT RUN in the environment this repo was written in (no GPU, no model downloads). What IS tested: the data pipeline
and the --dry-run planner below. Run the real thing on a GPU machine:

    pip install -e ".[train]"
    python -m llmlab.finetune.lora_sft --train out/train.jsonl --val out/val.jsonl \
        --model Qwen/Qwen2.5-0.5B-Instruct --out out/student-lora

Start tiny (0.5B) to prove the loop end to end, then scale the model up. Library APIs (TRL especially) change
between releases; if an import or argument fails, check the installed version's docs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from .data import stats, validate_example


@dataclass
class TrainConfig:
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    out: str = "out/student-lora"
    epochs: int = 3
    lr: float = 2e-4
    batch_size: int = 4
    grad_accum: int = 4
    max_seq_len: int = 1024
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    seed: int = 13


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def plan(cfg: TrainConfig, train: list[dict], val: list[dict]) -> dict:
    """What a run would do, computed without importing torch. Fails fast on bad data."""
    bad = {i: p for i, ex in enumerate(train + val) if (p := validate_example(ex))}
    if bad:
        raise ValueError(f"{len(bad)} invalid examples, first: {next(iter(bad.items()))}")
    eff_batch = cfg.batch_size * cfg.grad_accum
    steps = math.ceil(len(train) / eff_batch) * cfg.epochs
    s = stats(train)
    return {"config": asdict(cfg), "train": s, "val_n": len(val), "effective_batch": eff_batch, "optimizer_steps": steps,
            "approx_tokens_seen": s.get("approx_tokens_total", 0) * cfg.epochs,
            "warnings": (["fewer than 200 training examples: expect style transfer at best, not new knowledge"] if len(train) < 200 else [])
                        + (["no validation set: you cannot detect overfitting"] if not val else [])}


def train(cfg: TrainConfig, train_rows: list[dict], val_rows: list[dict]) -> None:  # pragma: no cover - needs GPU stack
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    peft_cfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                          target_modules="all-linear", task_type="CAUSAL_LM")
    args = SFTConfig(
        output_dir=cfg.out, num_train_epochs=cfg.epochs, learning_rate=cfg.lr,
        per_device_train_batch_size=cfg.batch_size, gradient_accumulation_steps=cfg.grad_accum,
        max_length=cfg.max_seq_len, logging_steps=10, eval_strategy="epoch" if val_rows else "no",
        save_strategy="epoch", seed=cfg.seed, bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        assistant_only_loss=False,   # flip to True if your chat template supports generation masks
    )
    ds = lambda rows: Dataset.from_list([{"messages": r["messages"]} for r in rows])
    trainer = SFTTrainer(model=cfg.model, args=args, train_dataset=ds(train_rows),
                         eval_dataset=ds(val_rows) if val_rows else None, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(cfg.out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val")
    ap.add_argument("--dry-run", action="store_true", help="validate data and print the plan; do not train")
    for f, v in asdict(TrainConfig()).items():
        ap.add_argument(f"--{f.replace('_', '-')}", type=type(v), default=v)
    a = ap.parse_args(argv)
    cfg = TrainConfig(**{k: getattr(a, k) for k in asdict(TrainConfig())})
    train_rows = read_jsonl(a.train)
    val_rows = read_jsonl(a.val) if a.val else []
    try:
        p = plan(cfg, train_rows, val_rows)
    except ValueError as e:
        print(f"data check failed: {e}", file=sys.stderr)
        return 2
    print(json.dumps(p, indent=2))
    if a.dry_run:
        return 0
    train(cfg, train_rows, val_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
