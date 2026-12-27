export PYTHONPATH := .
export LLMLAB_LLM ?= fake

.PHONY: install test eval gate labels demo-labels calibrate research distill sft-dry gateway
install:        ## pip install -e ".[dev]"
	pip install -e ".[dev]"
test:
	python -m pytest
eval:
	python -m llmlab eval --out out/eval.json
gate: eval      ## fail if the current run regressed against the committed baseline
	python -m llmlab.llmops.gate --baseline baselines/baseline_fake.json --candidate out/eval.json \
	  --max-drop recall@4=0.02 --max-drop judge_mean=0.3 --max-drop citation_rate=0.05 --max-rise false_refusal_rate=0.05
labels: eval    ## blind CSV for humans to fill in
	python -m llmlab labels --report out/eval.json --out out/labeling_sheet.csv
demo-labels:    ## SYNTHETIC labels, for exercising the calibration code only
	python scripts/make_demo_labels.py
calibrate: eval
	python -m llmlab calibrate --report out/eval.json --labels data/eval/human_labels_demo.jsonl
research:
	python -m llmlab research "What is the PTO carry over limit and how long is parental leave?"
distill:
	python -m llmlab distill --out out/distill
sft-dry: distill
	python -m llmlab.finetune.lora_sft --train out/distill/train.jsonl --val out/distill/val.jsonl --dry-run
gateway:
	uvicorn llmlab.gateway.app:create_app --factory --port 8000
