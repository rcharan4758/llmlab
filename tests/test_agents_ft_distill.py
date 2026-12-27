import json

import pytest

from conftest import ScriptedLLM
from llmlab.agents import ResearchAssistant
from llmlab.distill import compare, distill
from llmlab.evals import LLMJudge, load_examples
from llmlab.finetune import build_sft_examples, dedupe, split, stats, validate_example, write_jsonl
from llmlab.finetune.lora_sft import main as sft_main


# ---- research agent ------------------------------------------------------------------------------------------------
def test_agent_plans_researches_in_parallel_and_writes_cited_report(stack, fake_llm):
    out = ResearchAssistant(fake_llm, stack.rag).run("What is the PTO carry over limit and how long is parental leave?")
    assert len(out.plan) == 2 and len(out.findings) == 2
    assert "5 unused PTO days" in out.report and "16 weeks" in out.report
    assert out.citations and all(c in stack.index.by_id for c in out.citations)
    assert out.llm_calls == 5 and not out.budget_exhausted      # plan + 2 research + critic + writer


def test_agent_budget_is_a_hard_cap_and_still_returns_a_report(stack, fake_llm):
    out = ResearchAssistant(fake_llm, stack.rag, max_llm_calls=3).run("What is the PTO carry over limit and how long is parental leave?")
    assert out.llm_calls <= 3 and out.budget_exhausted
    assert any("budget" in n for n in out.notes)
    assert out.report


def test_agent_survives_a_broken_planner_and_critic(stack):
    from llmlab.core import FakeLLM

    class Broken(FakeLLM):
        def complete(self, messages, **kw):
            if kw.get("task") in ("plan", "critique"):
                from llmlab.core.llm import Completion
                return Completion(text="not json", model="broken")
            return super().complete(messages, **kw)

    out = ResearchAssistant(Broken(), stack.rag).run("How many days of PTO do full-time employees accrue per year?")
    assert out.plan == ["How many days of PTO do full-time employees accrue per year?"]   # falls back to the question itself
    assert "20 days" in out.report


def test_agent_follow_up_round_runs_when_critic_asks_and_dedupes_repeats(stack, fake_llm):
    class AskingCritic(type(fake_llm)):
        n = 0

        def complete(self, messages, **kw):
            if kw.get("task") == "critique":
                from llmlab.core.llm import Completion
                AskingCritic.n += 1
                return Completion(text=json.dumps({"sufficient": False, "followups": ["How many days of PTO accrue per year?"]}), model="x")
            return super().complete(messages, **kw)

    out = ResearchAssistant(AskingCritic(), stack.rag, max_rounds=3, max_llm_calls=30).run("How long is parental leave?")
    asked = [f.sub.lower() for f in out.findings]
    assert len(asked) == len(set(asked))                # the same follow-up is never asked twice
    assert out.rounds == 2 and out.notes                # second round ran, then the critic had nothing new to add


def test_agent_respects_acl(stack, fake_llm):
    out = ResearchAssistant(fake_llm, stack.rag).run("What is the base salary band for a Senior Engineer?", acl=["all"])
    assert "150,000" not in out.report and all(f.refused for f in out.findings)


# ---- fine-tuning data ----------------------------------------------------------------------------------------------
REC = {"question": "How long is parental leave?", "contexts": ["Parental leave is paid for 16 weeks."], "answer": "16 weeks [1]."}


def test_sft_examples_are_chat_format_and_valid():
    ex = build_sft_examples([REC])[0]
    assert [m["role"] for m in ex["messages"]] == ["system", "user", "assistant"]
    assert "How long is parental leave?" in ex["messages"][1]["content"]
    assert validate_example(ex) == []


def test_validation_rejects_bad_citations_and_empty_turns():
    ex = build_sft_examples([{**REC, "answer": "16 weeks [3]."}])[0]
    assert "cites context" in validate_example(ex)[0]
    ex["messages"][2]["content"] = "  "
    assert "empty" in " ".join(validate_example(ex))
    assert validate_example({"messages": []})


def test_dedupe_and_deterministic_split_ignore_input_order():
    exs = build_sft_examples([{**REC, "question": f"Question {i}?"} for i in range(200)])
    unique, removed = dedupe(exs + exs[:10])
    assert len(unique) == 200 and removed == 10
    t1, v1 = split(unique, 0.1)
    t2, v2 = split(list(reversed(unique)), 0.1)
    assert {e["messages"][1]["content"] for e in v1} == {e["messages"][1]["content"] for e in v2}
    assert 5 <= len(v1) <= 40 and len(t1) + len(v1) == 200


def test_write_jsonl_returns_stable_hash(tmp_path):
    exs = build_sft_examples([REC])
    h1 = write_jsonl(tmp_path / "a.jsonl", exs)
    assert h1 == write_jsonl(tmp_path / "b.jsonl", exs) and stats(exs)["n"] == 1


def test_lora_dry_run_prints_plan_and_blocks_bad_data(tmp_path, capsys):
    exs = build_sft_examples([{**REC, "question": f"Q{i}?"} for i in range(40)])
    write_jsonl(tmp_path / "t.jsonl", exs)
    assert sft_main(["--train", str(tmp_path / "t.jsonl"), "--dry-run", "--batch-size", "4", "--grad-accum", "2", "--epochs", "2"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["effective_batch"] == 8 and plan["optimizer_steps"] == 10 and plan["warnings"]
    bad = build_sft_examples([{**REC, "answer": "x [9]"}])
    write_jsonl(tmp_path / "bad.jsonl", bad)
    assert sft_main(["--train", str(tmp_path / "bad.jsonl"), "--dry-run"]) == 2


# ---- distillation --------------------------------------------------------------------------------------------------
def test_distill_filters_refusals_and_low_scores_and_writes_manifest(stack, fake_llm, qa_path, tmp_path):
    qs = [e.question for e in load_examples(qa_path) if e.acl == ["all"] or e.acl == ["engineering"]]
    qs = [e.question for e in load_examples(qa_path)]
    res = distill(stack.rag, LLMJudge(fake_llm, stack.prompts), qs, tmp_path, min_score=4)
    m = res.manifest
    assert m["counts"]["asked"] == len(qs) and m["counts"]["kept"] > 10 and m["counts"]["rejected"] >= 2
    assert m["counts"]["train"] + m["counts"]["val"] == m["counts"]["kept"]
    rejected = [json.loads(line) for line in (tmp_path / "rejected.jsonl").read_text().splitlines()]
    assert any(r["reason"] == "teacher refused" for r in rejected)
    train = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert all(validate_example(e) == [] for e in train)
    import hashlib
    assert hashlib.sha256((tmp_path / "train.jsonl").read_bytes()).hexdigest() == m["train_sha256"]


def test_distill_rejects_when_judge_is_unparseable(stack, fake_llm, tmp_path):
    res = distill(stack.rag, LLMJudge(ScriptedLLM("garbage"), stack.prompts), ["How long is parental leave?"], tmp_path)
    assert res.kept == 0 and "unparseable" in (tmp_path / "rejected.jsonl").read_text()


def test_compare_ships_student_only_when_quality_and_refusals_hold():
    teacher = {"answer_f1": 0.80, "judge_mean": 4.5, "citation_rate": 0.95, "refusal_accuracy": 1.0, "false_refusal_rate": 0.02}
    good = {"answer_f1": 0.78, "judge_mean": 4.4, "citation_rate": 0.94, "refusal_accuracy": 1.0, "false_refusal_rate": 0.03}
    weak = {**good, "answer_f1": 0.60}
    over_refuses = {**good, "refusal_accuracy": 0.6}
    assert compare(teacher, good)["ship_student"] is True
    assert compare(teacher, weak)["ship_student"] is False
    assert compare(teacher, over_refuses)["ship_student"] is False
    assert compare(teacher, good, cost_per_1k_teacher=1.0, cost_per_1k_student=0.1)["cost_ratio"] == 0.1
