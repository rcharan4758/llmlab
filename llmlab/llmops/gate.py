"""CI regression gate: fail the build when a candidate run is worse than the baseline.

Usage:  python -m llmlab.llmops.gate --baseline baseline.json --candidate candidate.json \
            --max-drop "recall@4=0.02" --max-drop "answer_f1=0.03" --max-rise "false_refusal_rate=0.05"
Exit code 0 = ok, 1 = regression, 2 = bad input.
"""
from __future__ import annotations

import argparse
import json
import sys


def check(baseline: dict, candidate: dict, max_drop: dict[str, float], max_rise: dict[str, float]) -> list[str]:
    problems = []
    for metric, tol in max_drop.items():
        b, c = baseline.get(metric), candidate.get(metric)
        if b is None or c is None:
            problems.append(f"{metric}: missing in baseline or candidate")
        elif c < b - tol:
            problems.append(f"{metric}: {c} is more than {tol} below baseline {b}")
    for metric, tol in max_rise.items():
        b, c = baseline.get(metric), candidate.get(metric)
        if b is None or c is None:
            problems.append(f"{metric}: missing in baseline or candidate")
        elif c > b + tol:
            problems.append(f"{metric}: {c} is more than {tol} above baseline {b}")
    return problems


def _parse(pairs: list[str]) -> dict[str, float]:
    out = {}
    for p in pairs or []:
        k, v = p.rsplit("=", 1)
        out[k] = float(v)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--max-drop", action="append", default=[])
    ap.add_argument("--max-rise", action="append", default=[])
    a = ap.parse_args(argv)
    try:
        base = json.load(open(a.baseline))["metrics"]
        cand = json.load(open(a.candidate))["metrics"]
        problems = check(base, cand, _parse(a.max_drop), _parse(a.max_rise))
    except (OSError, KeyError, ValueError) as e:
        print(f"gate: bad input: {e}", file=sys.stderr)
        return 2
    if problems:
        print("REGRESSION:\n  " + "\n  ".join(problems))
        return 1
    print("gate: ok, no regressions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
