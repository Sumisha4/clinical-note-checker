"""Score a system on E3, the planted errors in model-written notes (plan section 5, secondary result).

Scored like the development set: errors detected when at most 5% of the E3 controls are flagged,
overall, by error type and by the model that wrote the note. Recall with the top 10% reviewed is
reported too, so E3 can sit beside E1 and E2. Intervals are 95% bootstrap intervals over the 111
source transcripts (``base_visit``): the edits of one transcript, across the three notes, are
resampled together.

    python -m notecheck.evaluate_e3 --scores results/test/claude_e3.jsonl --out results/test/claude_e3_report.json
    python -m notecheck.evaluate_e3 --scores results/test/ours_e3.jsonl --versus results/test/minicheck_e3.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import metrics, stats
from .dev_eval import MAX_FALSE_FLAG_PCT, threshold_at
from .evaluate import _recall10, load_scores, sha256

ROOT = Path(__file__).resolve().parents[1]
E3 = ROOT / "data/e3"
STATEMENTS = E3 / "e3_statements.jsonl"


def load_statements(path: Path = STATEMENTS, verify: bool = True) -> list[dict]:
    if verify:
        frozen = json.loads((path.parent / "MANIFEST.json").read_text())["files"][path.name]["sha256"]
        if sha256(path) != frozen:
            raise RuntimeError(f"{path.name} does not match the frozen E3 in MANIFEST.json")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def detected_at_5pct(scores: np.ndarray, is_error: np.ndarray) -> float:
    """Share of errors scoring above the threshold that flags at most 5% of the controls."""
    if not is_error.any() or is_error.all():
        return float("nan")
    t = threshold_at(scores[~is_error], MAX_FALSE_FLAG_PCT)
    return float((scores[is_error] > t).mean())


def report(statements: list[dict], scores: np.ndarray, versus: np.ndarray | None = None,
           n_boot: int = stats.N_BOOT, seed: int = stats.SEED) -> dict:
    err = np.array([bool(s["is_error"]) for s in statements])
    visits = np.array([s["base_visit"] for s in statements])
    types = np.array([s["error_type"] for s in statements])
    models = np.array([s["model"] for s in statements])
    t = threshold_at(scores[~err], MAX_FALSE_FLAG_PCT)
    n = len(statements)
    out = {
        "set": "E3", "statements": n, "errors": int(err.sum()), "controls": int((~err).sum()),
        "n_boot": n_boot, "seed": seed, "threshold": t,
        "false_flag_rate": float((scores[~err] > t).mean()),
        "detected_at_5pct": stats.bootstrap_ci(visits, scores, err, detected_at_5pct, n_boot, seed),
        "reviewed_at_10pct": metrics.budget_k(n, metrics.PRIMARY_BUDGET_PCT),
        "max_recall_at_10pct": metrics.max_recall(n, int(err.sum())),
        "recall_at_10pct": stats.bootstrap_ci(visits, scores, err, _recall10, n_boot, seed),
        "pr_area": metrics.average_precision(scores, err),
        "by_type": {}, "by_model": {},
    }
    for k in sorted(set(types[err])):
        m = types == k
        out["by_type"][k] = {"n": int(m.sum()), "detected": int((scores[m] > t).sum()),
                             "rate": float((scores[m] > t).mean())}
    for k in sorted(set(models)):           # threshold of the whole set; controls of that model's notes
        m = models == k
        e, c = m & err, m & ~err
        out["by_model"][k] = {"errors": int(e.sum()), "detected": int((scores[e] > t).sum()),
                              "rate": float((scores[e] > t).mean()),
                              "controls": int(c.sum()), "controls_flagged": int((scores[c] > t).sum())}
    if versus is not None:
        out["vs"] = {name: stats.paired_bootstrap(visits, scores, versus, err, fn, n_boot, seed)
                     for name, fn in (("detected_at_5pct", detected_at_5pct), ("recall_at_10pct", _recall10))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", required=True)
    ap.add_argument("--versus", help="scores of the system to compare against (paired bootstrap)")
    ap.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    ap.add_argument("--out", help="write the JSON report here as well as printing it")
    a = ap.parse_args()
    st = load_statements()
    sc = load_scores(a.scores, st)
    vs = load_scores(a.versus, st) if a.versus else None
    text = json.dumps(report(st, sc, vs, a.n_boot), indent=2)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
