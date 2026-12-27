"""Teacher vs student comparison on the SAME eval set. A student is only worth shipping if it keeps quality and cuts cost."""
from __future__ import annotations

HIGHER_IS_BETTER = ["recall@4", "answer_f1", "citation_rate", "refusal_accuracy", "judge_mean", "judge_pass_rate"]
LOWER_IS_BETTER = ["false_refusal_rate", "latency_ms_mean"]


def compare(teacher: dict, student: dict, keep_threshold: float = 0.95, cost_per_1k_teacher: float | None = None,
            cost_per_1k_student: float | None = None) -> dict:
    rows = {}
    for m in HIGHER_IS_BETTER:
        if m in teacher and m in student and teacher[m]:
            rows[m] = {"teacher": teacher[m], "student": student[m], "retained": round(student[m] / teacher[m], 4)}
    for m in LOWER_IS_BETTER:
        if m in teacher and m in student:
            rows[m] = {"teacher": teacher[m], "student": student[m],
                       "delta": round(student[m] - teacher[m], 4)}
    quality = [r["retained"] for k, r in rows.items() if k in ("answer_f1", "judge_mean", "citation_rate") and "retained" in r]
    refusal_ok = student.get("refusal_accuracy", 1) >= teacher.get("refusal_accuracy", 1) - 0.05
    keeps = bool(quality) and min(quality) >= keep_threshold and refusal_ok
    out = {"metrics": rows, "quality_retained_min": round(min(quality), 4) if quality else None,
           "refusal_behaviour_preserved": refusal_ok, "ship_student": keeps}
    if cost_per_1k_teacher and cost_per_1k_student:
        out["cost_ratio"] = round(cost_per_1k_student / cost_per_1k_teacher, 4)
    out["verdict"] = ("student keeps >= {:.0%} of teacher quality and preserves refusal behaviour: candidate to ship".format(keep_threshold)
                      if keeps else "student falls short of the quality or refusal bar: keep the teacher or improve the data")
    return out
