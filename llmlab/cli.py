"""Command line: python -m llmlab <command>. LLM comes from LLMLAB_LLM (groq|fake) or GROQ_API_KEY presence."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core.llm import make_llm
from .evals.calibration import calibrate, confusion, labeling_sheet, load_human_labels
from .evals.datasets import load_examples
from .evals.judge import LLMJudge
from .evals.runner import run_eval
from .llmops.registry import RunRegistry
from .stack import DEFAULT_CORPUS, DEFAULT_QA, build_stack


def _stack(args, graph=False):
    llm = make_llm(args.llm)
    return llm, build_stack(llm, args.corpus, k=args.k, with_graph=graph)


def cmd_ask(a):
    llm, st = _stack(a, graph=a.graph)
    pipe = st.graphrag if a.graph else st.rag
    ans = pipe.answer(a.question, a.acl)
    print(ans.text)
    print("\ncitations:", ", ".join(ans.citations) or "none", "| prompt:", ans.prompt_ref, "| model:", ans.model)


def cmd_eval(a):
    llm, st = _stack(a, graph=a.graph)
    pipe = st.graphrag if a.graph else st.rag
    rep = run_eval(pipe, load_examples(a.dataset), LLMJudge(llm, st.prompts))
    rep.save(a.out)
    RunRegistry(Path(a.out).with_suffix(".runs.jsonl")).record(
        metrics=rep.metrics, prompts={"rag_answer": rep.prompt_ref}, model=rep.model, config={"k": a.k, "graph": a.graph}, tag=a.tag)
    print(rep.markdown())
    print(f"\nreport written to {a.out}")


def cmd_labels(a):
    data = json.loads(Path(a.report).read_text())
    labeling_sheet([r for r in data["per_example"] if "answer" in r], a.out)
    print(f"blind labeling sheet written to {a.out}: fill human_score_1_to_5 (1-5), then run `calibrate`")


def cmd_calibrate(a):
    data = json.loads(Path(a.report).read_text())
    judge = {r["id"]: r.get("judge_score") for r in data["per_example"]}
    human = load_human_labels(a.labels)
    rep = calibrate(human, judge, a.threshold)
    print(json.dumps(rep.to_dict(), indent=2))
    print("confusion (rows=human 1..5, cols=judge 1..5):")
    for row in confusion(human, judge):
        print("  ", row)


def cmd_research(a):
    from .agents.research import ResearchAssistant

    llm, st = _stack(a, graph=True)
    out = ResearchAssistant(llm, st.graphrag if a.graph else st.rag).run(a.question, a.acl)
    print(out.report)
    print("\ncitations:", ", ".join(out.citations) or "none", f"| rounds={out.rounds} llm_calls={out.llm_calls}")
    for n in out.notes:
        print("note:", n)


def cmd_distill(a):
    from .distill.pipeline import distill

    llm, st = _stack(a)
    qs = [e.question for e in load_examples(a.dataset) if e.answerable]
    res = distill(st.rag, LLMJudge(llm, st.prompts), qs, a.out, min_score=a.min_score)
    print(json.dumps(res.manifest, indent=2))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="llmlab")
    ap.add_argument("--llm", choices=["fake", "groq"], help="default: LLMLAB_LLM, else groq if GROQ_API_KEY, else fake")
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    ap.add_argument("-k", type=int, default=4)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ask"); s.add_argument("question"); s.add_argument("--acl", nargs="*", default=["all"]); s.add_argument("--graph", action="store_true"); s.set_defaults(fn=cmd_ask)
    s = sub.add_parser("eval"); s.add_argument("--dataset", default=str(DEFAULT_QA)); s.add_argument("--out", default="out/eval.json"); s.add_argument("--graph", action="store_true"); s.add_argument("--tag", default="dev"); s.set_defaults(fn=cmd_eval)
    s = sub.add_parser("labels"); s.add_argument("--report", default="out/eval.json"); s.add_argument("--out", default="out/labeling_sheet.csv"); s.set_defaults(fn=cmd_labels)
    s = sub.add_parser("calibrate"); s.add_argument("--report", default="out/eval.json"); s.add_argument("--labels", required=True); s.add_argument("--threshold", type=int, default=4); s.set_defaults(fn=cmd_calibrate)
    s = sub.add_parser("research"); s.add_argument("question"); s.add_argument("--acl", nargs="*", default=["all"]); s.add_argument("--graph", action="store_true"); s.set_defaults(fn=cmd_research)
    s = sub.add_parser("distill"); s.add_argument("--dataset", default=str(DEFAULT_QA)); s.add_argument("--out", default="out/distill"); s.add_argument("--min-score", type=int, default=4); s.set_defaults(fn=cmd_distill)

    a = ap.parse_args(argv)
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
