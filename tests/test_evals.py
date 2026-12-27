import json

import pytest

from conftest import ScriptedLLM
from llmlab.core import FakeLLM
from llmlab.evals import LLMJudge, load_examples, run_eval
from llmlab.evals.calibration import calibrate, confusion, labeling_sheet, load_human_labels
from llmlab.evals.retrieval import mrr, ndcg_at_k, recall_at_k
from llmlab.llmops.gate import check, main as gate_main
from llmlab.llmops.registry import PromptRegistry, RunRegistry
from llmlab.stack import ROOT, build_stack


# ---- retrieval metrics --------------------------------------------------------------------------------------------
def test_retrieval_metrics_known_values():
    retrieved, gold = ["a", "b", "c", "a"], ["b", "z"]
    assert recall_at_k(retrieved, gold, 3) == 0.5
    assert mrr(retrieved, gold) == 0.5
    assert 0 < ndcg_at_k(retrieved, gold, 3) < 1
    assert ndcg_at_k(["b", "z"], ["b", "z"], 2) == pytest.approx(1.0)
    assert recall_at_k([], [], 3) == 1.0


# ---- judge ---------------------------------------------------------------------------------------------------------
def test_judge_repairs_one_unparseable_reply():
    j = LLMJudge(ScriptedLLM("garbage", '{"score": 4, "reason": "fine"}'))
    r = j.score("q", "a", "c", "ref")
    assert r.score == 4 and not r.parse_failed


def test_judge_reports_failure_instead_of_inventing_a_score():
    r = LLMJudge(ScriptedLLM("garbage")).score("q", "a", "c", "ref")
    assert r.score is None and r.parse_failed


def test_judge_clamps_out_of_range_scores_and_flags_them():
    r = LLMJudge(ScriptedLLM('{"score": 9, "reason": "x"}')).score("q", "a", "c", "ref")
    assert r.score == 5 and r.clamped


def test_pairwise_picks_the_better_answer_consistently():
    j = LLMJudge(FakeLLM())
    r = j.pairwise("How long is parental leave?", "Parental leave is paid for 16 weeks.",
                   "Parental leave is paid for 16 weeks.", "The sky is blue today.")
    assert r.winner == "a" and r.consistent


def test_pairwise_swap_exposes_position_bias():
    biased = LLMJudge(FakeLLM(position_bias=True))
    same = "Parental leave is paid for 16 weeks."
    r = biased.pairwise("q", same, same, same)
    assert r.winner == "inconsistent" and not r.consistent      # a biased judge picks 'A' in both orders
    assert LLMJudge(FakeLLM()).pairwise("q", same, same, same).winner == "tie"


# ---- calibration ---------------------------------------------------------------------------------------------------
def test_perfect_agreement():
    h = {str(i): s for i, s in enumerate([1, 2, 3, 4, 5, 4, 3, 5, 2, 1])}
    rep = calibrate(h, dict(h))
    assert rep.kappa_quadratic == 1.0 and rep.exact_agreement == 1.0 and rep.mean_bias == 0.0
    assert "strong" in rep.verdict


def test_lenient_judge_has_positive_bias_and_linear_correction_helps():
    human = {str(i): s for i, s in enumerate([1, 2, 2, 3, 3, 3, 4, 4, 5, 2, 3, 1])}
    judge = {k: min(5, v + 1) for k, v in human.items()}
    rep = calibrate(human, judge)
    assert rep.mean_bias > 0.5
    assert rep.mae_after_linear <= rep.mae_before


def test_calibration_requires_enough_data():
    with pytest.raises(ValueError):
        calibrate({"a": 3, "b": 4}, {"a": 3, "b": 4})


def test_labeling_sheet_is_blind_and_roundtrips(tmp_path):
    rows = [{"id": f"q{i}", "question": "q", "reference": "r", "answer": "a", "context": "c", "judge_score": 5} for i in range(10)]
    path = tmp_path / "sheet.csv"
    labeling_sheet(rows, path)
    header = path.read_text().splitlines()[0]
    assert "judge" not in header                     # labelers must never see the judge's score
    text = path.read_text().replace(",,\n", ",3\n").replace(",\n", ",3\n")
    path.write_text(text)
    assert set(load_human_labels(path).values()) == {3}


def test_confusion_matrix_counts():
    m = confusion({"a": 5, "b": 1}, {"a": 4, "b": 1})
    assert m[4][3] == 1 and m[0][0] == 1


# ---- runner, registry, gate ---------------------------------------------------------------------------------------
def test_eval_runner_metrics_on_sample_corpus(stack, qa_path, fake_llm):
    rep = run_eval(stack.rag, load_examples(qa_path), LLMJudge(fake_llm))
    m = rep.metrics
    assert m["n"] == 27
    assert m["recall@4"] == 1.0 and m["refusal_accuracy"] == 1.0
    assert m["judge_parse_failures"] == 0
    assert m["answer_f1"] > 0.6                   # two known extractive misses (q13, q17) keep this below 1.0


def test_smaller_k_hurts_multi_hop_recall(stack, qa_path, fake_llm):
    multi = [e for e in load_examples(qa_path) if e.type == "multi"]
    k4 = run_eval(stack.rag, multi, k=4).metrics["recall@4"]
    small = build_stack(fake_llm, k=1)
    k1 = run_eval(small.rag, multi, k=1).metrics["recall@1"]
    assert k1 < k4


def test_gate_detects_regressions_and_passes_clean_runs():
    base = {"recall@4": 0.95, "false_refusal_rate": 0.02}
    assert check(base, {"recall@4": 0.94, "false_refusal_rate": 0.03}, {"recall@4": 0.02}, {"false_refusal_rate": 0.05}) == []
    problems = check(base, {"recall@4": 0.80, "false_refusal_rate": 0.20}, {"recall@4": 0.02}, {"false_refusal_rate": 0.05})
    assert len(problems) == 2
    assert check(base, {}, {"recall@4": 0.02}, {})[0].startswith("recall@4: missing")


def test_gate_cli_exit_codes(tmp_path):
    b, c = tmp_path / "b.json", tmp_path / "c.json"
    b.write_text(json.dumps({"metrics": {"recall@4": 0.9}}))
    c.write_text(json.dumps({"metrics": {"recall@4": 0.5}}))
    assert gate_main(["--baseline", str(b), "--candidate", str(b), "--max-drop", "recall@4=0.01"]) == 0
    assert gate_main(["--baseline", str(b), "--candidate", str(c), "--max-drop", "recall@4=0.01"]) == 1
    assert gate_main(["--baseline", str(b), "--candidate", str(tmp_path / "missing.json")]) == 2


def test_prompt_versions_are_immutable_and_hash_changes(tmp_path):
    reg = PromptRegistry(tmp_path)
    v1 = reg.register("p", "sys", "Hello ${who}")
    v2 = reg.register("p", "sys", "Hi ${who}")
    assert (v1.version, v2.version) == (1, 2) and v1.digest != v2.digest
    assert reg.get("p", 1).template == "Hello ${who}"
    assert reg.get("p").version == 2
    msgs, _ = reg.render("p", 1, who="Raghu")
    assert msgs[1]["content"] == "Hello Raghu"
    with pytest.raises(KeyError):
        reg.get("p", 7)


def test_run_registry_appends_and_finds_latest(tmp_path):
    reg = RunRegistry(tmp_path / "runs.jsonl")
    reg.record(metrics={"a": 1}, prompts={}, model="m", tag="dev")
    reg.record(metrics={"a": 2}, prompts={}, model="m", tag="dev")
    assert len(reg.all()) == 2 and reg.latest("dev")["metrics"]["a"] == 2 and reg.latest("nope") is None


def test_demo_labels_run_through_calibration(stack, qa_path, fake_llm):
    rep = run_eval(stack.rag, load_examples(qa_path), LLMJudge(fake_llm))
    judge = {r["id"]: r["judge_score"] for r in rep.per_example}
    human = load_human_labels(ROOT / "data" / "eval" / "human_labels_demo.jsonl")
    cal = calibrate(human, judge)
    assert cal.n == 27 and -1 <= cal.kappa_quadratic <= 1 and cal.verdict
