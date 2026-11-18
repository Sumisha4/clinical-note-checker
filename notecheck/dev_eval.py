"""Score a system on the template development set (plan section 5, secondary result for E3):
detection per error type at a false-flag rate of at most 5% on the controls.

    python -m notecheck.dev_eval --scores runs/dev/minicheck.jsonl [--scores runs/dev/qwen_v1.jsonl ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import metrics
from .baselines.common import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data/dev/dev_statements.jsonl"
MAX_FALSE_FLAG_PCT = 5


def threshold_at(controls: np.ndarray, pct: int = MAX_FALSE_FLAG_PCT) -> float:
    """Smallest score t such that at most pct% of the controls score strictly above t."""
    allowed = pct * len(controls) // 100           # whole controls we may flag
    s = np.sort(controls)[::-1]
    t = s[allowed] if allowed < len(s) else -np.inf
    return float(t)


def report(statements: list[dict], scores: dict[str, float]) -> dict:
    missing = [s["id"] for s in statements if s["id"] not in scores]
    if missing:
        raise ValueError(f"{len(missing)} development statements unscored")
    sc = np.array([scores[s["id"]] for s in statements])
    err = np.array([s["is_error"] for s in statements])
    types = np.array([s["error_type"] for s in statements])
    t = threshold_at(sc[~err])
    out = {"controls": int((~err).sum()), "threshold": t,
           "false_flag_rate": float((sc[~err] > t).mean()),
           "pr_area": metrics.average_precision(sc, err), "by_type": {}}
    for k in sorted(set(types[err])) + ["all"]:
        m = err if k == "all" else (types == k)
        out["by_type"][k] = {"n": int(m.sum()), "detected": int((sc[m] > t).sum()),
                             "rate": float((sc[m] > t).mean())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", action="append", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    st = read_jsonl(DEV)
    res = {}
    for path in a.scores:
        rows = read_jsonl(path)
        res[Path(path).stem] = report(st, {r["id"]: float(r["score"]) for r in rows})
    kinds = list(next(iter(res.values()))["by_type"])
    print(f"{'system':28}" + "".join(f"{k[:13]:>15}" for k in kinds) + f"{'PR area':>10}")
    for name, r in res.items():
        print(f"{name:28}" + "".join(f"{r['by_type'][k]['detected']:>9}/{r['by_type'][k]['n']:<5}" for k in kinds)
              + f"{r['pr_area']:>10.3f}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
