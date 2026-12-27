"""Create SYNTHETIC demo 'human' labels so the calibration code can be exercised offline.

These are NOT real human judgments: they are the fake judge's scores with seeded random perturbations.
Before you quote any judge-vs-human agreement number, replace data/eval/human_labels_demo.jsonl with real labels:
  python -m llmlab eval ; python -m llmlab labels ; (label the CSV blind) ; python -m llmlab calibrate --labels <csv>
"""
import json
import random

from llmlab.core import FakeLLM
from llmlab.evals import LLMJudge, load_examples, run_eval
from llmlab.stack import DEFAULT_QA, ROOT, build_stack

llm = FakeLLM()
st = build_stack(llm)
rep = run_eval(st.rag, load_examples(DEFAULT_QA), LLMJudge(llm))
rng = random.Random(5)
rows = []
for r in rep.per_example:
    s = r["judge_score"]
    roll = rng.random()
    if roll < 0.22:
        s = min(5, s + 1)
    elif roll < 0.40:
        s = max(1, s - 1)
    rows.append({"id": r["id"], "score": s, "synthetic": True})
out = ROOT / "data" / "eval" / "human_labels_demo.jsonl"
out.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
print(f"wrote {len(rows)} SYNTHETIC labels to {out}")
