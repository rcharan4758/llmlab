"""Calibrating the judge against human labels.

A judge score is only meaningful if it tracks what people would say. This module answers:
  * how well do judge and humans agree? (quadratic-weighted Cohen's kappa, Spearman, exact / within-1 agreement)
  * is the judge systematically harsh or lenient? (mean signed bias)
  * do they agree on the decision that matters, pass/fail at a threshold?
  * can a simple linear correction improve the judge? (reported with before/after error)

Human labels must be collected blind (the labeler does not see the judge score): see ``labeling_sheet``.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class CalibrationReport:
    n: int
    kappa_quadratic: float
    spearman: float
    exact_agreement: float
    within_one: float
    mean_bias: float                 # judge - human; positive = judge is lenient
    pass_threshold: int
    pass_agreement: float            # agreement on (score >= threshold)
    pass_precision: float            # of judge-pass items, share humans also pass
    pass_recall: float               # of human-pass items, share the judge also passes
    mae_before: float
    mae_after_linear: float
    linear_fit: tuple[float, float]  # human ~ a * judge + b
    verdict: str

    def to_dict(self) -> dict:
        return asdict(self)


def _interpret(kappa: float) -> str:
    if kappa >= 0.8:
        return "strong agreement: judge can stand in for humans on this task"
    if kappa >= 0.6:
        return "substantial agreement: usable, spot-check disagreements"
    if kappa >= 0.4:
        return "moderate agreement: use for trends only; do not gate releases on it"
    return "weak agreement: do not trust this judge; fix the rubric or change the judge model"


def calibrate(human: dict[str, int], judge: dict[str, int | None], pass_threshold: int = 4) -> CalibrationReport:
    ids = [i for i in human if judge.get(i) is not None]
    if len(ids) < 5:
        raise ValueError(f"need at least 5 labelled items with judge scores, got {len(ids)}")
    h = np.array([human[i] for i in ids], dtype=float)
    j = np.array([judge[i] for i in ids], dtype=float)

    from scipy.stats import spearmanr
    from sklearn.metrics import cohen_kappa_score

    kappa = float(cohen_kappa_score(h.astype(int), j.astype(int), weights="quadratic", labels=[1, 2, 3, 4, 5]))
    rho = float(spearmanr(h, j).statistic) if np.std(h) > 0 and np.std(j) > 0 else 0.0
    hp, jp = h >= pass_threshold, j >= pass_threshold
    tp = float(np.sum(hp & jp))
    a, b = (np.polyfit(j, h, 1) if np.std(j) > 0 else (0.0, float(h.mean())))
    corrected = np.clip(a * j + b, 1, 5)
    return CalibrationReport(
        n=len(ids), kappa_quadratic=round(kappa, 4), spearman=round(rho, 4),
        exact_agreement=round(float(np.mean(h == j)), 4), within_one=round(float(np.mean(np.abs(h - j) <= 1)), 4),
        mean_bias=round(float(np.mean(j - h)), 4), pass_threshold=pass_threshold,
        pass_agreement=round(float(np.mean(hp == jp)), 4),
        pass_precision=round(tp / max(float(jp.sum()), 1.0), 4), pass_recall=round(tp / max(float(hp.sum()), 1.0), 4),
        mae_before=round(float(np.mean(np.abs(j - h))), 4), mae_after_linear=round(float(np.mean(np.abs(corrected - h))), 4),
        linear_fit=(round(float(a), 4), round(float(b), 4)), verdict=_interpret(kappa),
    )


def confusion(human: dict[str, int], judge: dict[str, int | None]) -> list[list[int]]:
    """5x5 matrix, rows = human score 1..5, columns = judge score 1..5."""
    m = [[0] * 5 for _ in range(5)]
    for i, hv in human.items():
        jv = judge.get(i)
        if jv is not None:
            m[hv - 1][jv - 1] += 1
    return m


def labeling_sheet(rows: list[dict], path: str | Path, seed: int = 7) -> None:
    """Write a BLIND CSV for human labelers (shuffled; judge scores deliberately omitted)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "question", "reference", "answer", "context", "human_score_1_to_5"])
        w.writeheader()
        for i in order:
            r = rows[int(i)]
            w.writerow({"id": r["id"], "question": r["question"], "reference": r["reference"], "answer": r["answer"],
                        "context": r["context"], "human_score_1_to_5": ""})


def load_human_labels(path: str | Path) -> dict[str, int]:
    """Read labels from a JSONL ({"id","score"}) or the CSV produced by ``labeling_sheet``."""
    p = Path(path)
    out: dict[str, int] = {}
    if p.suffix == ".csv":
        for row in csv.DictReader(p.open(encoding="utf-8")):
            if row["human_score_1_to_5"].strip():
                out[row["id"]] = int(row["human_score_1_to_5"])
    else:
        import json

        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                out[d["id"]] = int(d["score"])
    return out
