"""Post-hoc analyses, decided 30 November 2026 after every test and probe score was in.

    python -m notecheck.posthoc --out results/test/posthoc.json

Neither analysis was planned before scoring; report them as post hoc.

1. Probe, paired: neutral_higher of cf_full_noneutral minus that of cf_full, on the same 99
   probe sentences, with a paired bootstrap over visits (probe_eval gives only separate intervals).
2. E1, openers: how much of the ours-minus-MiniCheck recall gap (top 10%) comes from target
   statements that are patient-introduction openers ("X is a 62-year-old male who presents ...").
   The ranking is kept whole; only the targets are split. Also the paired difference with the
   opener targets left out of the target set (the statements stay in the ranking).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from . import stats
from .baselines.common import read_jsonl
from .evaluate import load_scores, load_statements
from .metrics import PRIMARY_BUDGET_PCT, budget_k, expected_hits_at
from .probe_eval import PROBE, _higher, _scores, split_probe

OPENER = re.compile(r"year.?old.*\b(presents?|here|comes)\b", re.I)
E1_SYSTEMS = {"ours": "checker_cf_full", "minicheck": "minicheck", "claude": "claude",
              "noneutral": "checker_cf_full_noneutral", "anli": "checker_anli_matched"}


def _recall(scores: np.ndarray, target: np.ndarray) -> float:
    if not target.any():
        return float("nan")
    k = budget_k(len(scores), PRIMARY_BUDGET_PCT)
    return float(expected_hits_at(scores, target, [k])[0] / target.sum())


def probe_paired(probe_dir: Path) -> dict:
    probe = split_probe(read_jsonl(PROBE))
    visits = np.array([s["base_visit"] for s in probe["original"]])
    higher = {}
    for name in ("cf_full_noneutral", "cf_full"):
        sc = {c: _scores(probe_dir / f"checker_{name}_probe.jsonl", [s["id"] for s in rows], "probe")
              for c, rows in probe.items()}
        higher[name] = _higher(sc["neutral"], sc["original"]).astype(float)
    r = stats.paired_bootstrap(visits, higher["cf_full_noneutral"], higher["cf_full"],
                               np.ones(len(visits), bool), lambda s, _: float(np.mean(s)))
    return {"measure": "neutral_higher", "a": "cf_full_noneutral", "b": "cf_full", **r}


def e1_openers(results: Path) -> dict:
    st = load_statements("e1")
    target = np.array([s["is_target"] for s in st])
    opener = np.array([bool(OPENER.search(s["statement"])) for s in st])
    visits = np.array([s["visit_id"] for s in st])
    k = budget_k(len(st), PRIMARY_BUDGET_PCT)
    scores = {n: np.asarray(load_scores(str(results / f"{f}_e1.jsonl"), st), float) for n, f in E1_SYSTEMS.items()}
    hits = {n: {"opener_targets": float(expected_hits_at(sc, target & opener, [k])[0]),
                "other_targets": float(expected_hits_at(sc, target & ~opener, [k])[0]),
                "openers_in_top10": float(expected_hits_at(sc, opener, [k])[0])} for n, sc in scores.items()}
    gap = {part: hits["ours"][part] - hits["minicheck"][part] for part in ("opener_targets", "other_targets")}
    out = {"targets": int(target.sum()), "opener_targets": int((target & opener).sum()), "openers": int(opener.sum()),
           "reviewed": k, "expected_hits": hits,
           "gap_vs_minicheck_targets": gap,
           "gap_vs_minicheck_points": {p: 100 * v / target.sum() for p, v in gap.items()}}
    for name, tgt in (("all_targets", target), ("without_opener_targets", target & ~opener)):
        out[f"ours_minus_minicheck_{name}"] = stats.paired_bootstrap(visits, scores["ours"], scores["minicheck"], tgt, _recall)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results/test")
    ap.add_argument("--probe-dir", default="results/probe")
    ap.add_argument("--out")
    a = ap.parse_args()
    report = {"probe_neutral_paired": probe_paired(Path(a.probe_dir)), "e1_openers": e1_openers(Path(a.results))}
    print(json.dumps(report, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
