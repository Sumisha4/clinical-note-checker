"""Error analysis by error type (plan section 7): which errors each system catches.

For each system, the statements are ranked once over the whole test set and the top 10% are
"reviewed", as in the primary metric. Each category's recall is the share of its statements that
fall in that reviewed set (ties counted in expectation, as in metrics.py). Categories:

    E1  per annotated error claim: error type (Hallucination, Misunderstanding, Inference) and
        severity (High, Low, NMR); a statement with several claims counts once per category
    E2  how many of the 5 clinicians marked the statement critical (1 to 5); the note's model

These are descriptive: no intervals, and small categories are noisy (n is reported).

    python -m notecheck.error_analysis --set e1 --scores claude=results/test/claude_e1.jsonl \
        --scores minicheck=results/test/minicheck_e1.jsonl --out results/test/error_analysis_e1.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from .evaluate import load_scores, load_statements
from .metrics import PRIMARY_BUDGET_PCT, budget_k, expected_hits_at


def categories(name: str, statements: list[dict]) -> dict[str, np.ndarray]:
    """Category name -> boolean mask over the statements."""
    groups: dict[str, set[int]] = defaultdict(set)
    for i, s in enumerate(statements):
        if name == "e1":
            for e in s["errors"]:
                groups[f"type: {e['error_type']}"].add(i)
                groups[f"severity: {e['severity']}"].add(i)
                groups[f"type x severity: {e['error_type']} / {e['severity']}"].add(i)
            if s["is_target"]:
                groups["target (high severity)"].add(i)
        else:
            if s["n_critical"]:
                groups[f"critical marks: {s['n_critical']} of 5"].add(i)
            if s["is_target"]:
                groups["target (critical, 3+ of 5)"].add(i)
                groups[f"target by note model: {s['model']}"].add(i)
        if s["is_error"]:
            groups["any error"].add(i)
    n = len(statements)
    out = {}
    for g, idx in sorted(groups.items()):
        m = np.zeros(n, dtype=bool)
        m[list(idx)] = True
        out[g] = m
    return out


def recall_by_category(scores: np.ndarray, cats: dict[str, np.ndarray], budget_pct: int = PRIMARY_BUDGET_PCT) -> dict:
    k = budget_k(len(scores), budget_pct)
    return {g: {"n": int(m.sum()), "recall": float(expected_hits_at(scores, m, [k])[0] / m.sum())}
            for g, m in cats.items() if m.sum()}


def analyse(name: str, systems: dict[str, str]) -> dict:
    statements = load_statements(name)
    cats = categories(name, statements)
    out = {"set": name.upper(), "budget_pct": PRIMARY_BUDGET_PCT, "statements": len(statements), "systems": {}}
    for sys_name, path in systems.items():
        out["systems"][sys_name] = recall_by_category(load_scores(path, statements), cats)
    return out


def table(report: dict) -> str:
    names = list(report["systems"])
    cats = list(next(iter(report["systems"].values())))
    lines = ["| Category | n | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for c in cats:
        n = report["systems"][names[0]][c]["n"]
        lines.append(f"| {c} | {n} | " + " | ".join(f"{report['systems'][s][c]['recall']:.1%}" for s in names) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True, choices=["e1", "e2"])
    ap.add_argument("--scores", action="append", required=True, help="name=path, repeatable")
    ap.add_argument("--out")
    a = ap.parse_args()
    rep = analyse(a.set, dict(s.split("=", 1) for s in a.scores))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rep, f, indent=1)
    print(table(rep))


if __name__ == "__main__":
    main()
