"""Why our checker (cf_full) falls short on E1 and E2: three descriptive checks.

    python -m notecheck.error_analysis_checker --out results/test/error_analysis_checker.json

1. E2 recall of targets (top 10% reviewed) by statement length in words. PriMock57 notes are
   largely telegraphic fragments ("NKDA.", "meds: nil."), unlike the full sentences of the
   training notes.
2. Share of correct statements that mention a family member and still land in the top 10%,
   against all other correct statements: does the checker flag family words by themselves?
3. Training labels: cf_full controls (labelled supported) that are patient-introduction openers
   ("X is a 60-year-old male who presents ..."), and how many of those state an age the
   transcript never mentions. These are lexical checks, so the counts are estimates.

All descriptive, no intervals. Ties are resolved in expectation, as in the primary metric.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .evaluate import load_scores, load_statements
from .metrics import PRIMARY_BUDGET_PCT, budget_k, expected_hits_at

SYSTEMS = {"ours": "checker_cf_full", "noneutral": "checker_cf_full_noneutral", "anli": "checker_anli_matched",
           "qwen": "qwen", "minicheck": "minicheck", "claude": "claude"}
LENGTH_BINS = [(1, 3), (4, 6), (7, 10), (11, 10_000)]
FAMILY = re.compile(r"\b(mum|mom|mother|dad|father|wife|husband|son|daughter|brother|sister|family|fh|"
                    r"grandmother|grandfather|aunt|uncle|partner|parents?)\b", re.I)
OPENER = re.compile(r"year.?old.*\b(presents?|here|comes)\b", re.I)


def _scores(system: str, set_name: str, statements: list[dict], results: Path) -> np.ndarray:
    return np.asarray(load_scores(str(results / f"{system}_{set_name}.jsonl"), statements), float)


def _top_share(scores: np.ndarray, mask: np.ndarray) -> float:
    """Expected share of ``mask`` statements in the reviewed top 10%."""
    k = budget_k(len(scores), PRIMARY_BUDGET_PCT)
    return float(expected_hits_at(scores, mask, [k])[0] / mask.sum())


def recall_by_length(results: Path) -> dict:
    st = load_statements("e2")
    words = np.array([len(s["statement"].split()) for s in st])
    target = np.array([s["is_target"] for s in st])
    out = {"bins": {}}
    for lo, hi in LENGTH_BINS:
        name = f"{lo}-{hi}" if hi < 10_000 else f"{lo}+"
        m = target & (words >= lo) & (words <= hi)
        out["bins"][name] = {"targets": int(m.sum()), "statements": int(((words >= lo) & (words <= hi)).sum()),
                             "recall": {n: _top_share(_scores(f, "e2", st, results), m) for n, f in SYSTEMS.items()}}
    return out


def family_flags(results: Path) -> dict:
    out = {}
    for set_name in ("e1", "e2"):
        st = load_statements(set_name)
        fam = np.array([bool(FAMILY.search(s["statement"])) for s in st])
        ok = ~np.array([s["is_error"] for s in st])
        out[set_name] = {"correct_family": int((fam & ok).sum()), "correct_other": int((~fam & ok).sum()),
                         "share_in_top10": {n: {"family": _top_share(sc, fam & ok), "other": _top_share(sc, ~fam & ok)}
                                            for n, f in SYSTEMS.items()
                                            for sc in [_scores(f, set_name, st, results)]}}
    return out


def _turns_text(t: dict) -> str:
    return " ".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in t["turns"]).lower()


def training_openers(train: Path) -> dict:
    transcripts = {json.loads(l)["visit_id"]: json.loads(l) for l in open(train.with_name(train.name + "_transcripts.jsonl"))}
    rows = [json.loads(l) for l in open(train.with_name(train.name + "_statements.jsonl"))]
    openers = [r for r in rows if OPENER.search(r["statement"])]
    supported = [r for r in openers if not r["is_error"]]
    with_age = unstated = 0
    for r in supported:
        m = re.search(r"(\d+)\s*-?\s*year", r["statement"])
        if not m:
            continue
        with_age += 1
        text = _turns_text(transcripts[r["visit_id"]])
        if not (re.search(rf"\b{m.group(1)}\b", text) or re.search(r"\b(years? old|age)\b", text)):
            unstated += 1
    return {"statements": len(rows), "openers": len(openers), "openers_labelled_supported": len(supported),
            "supported_openers_with_age": with_age, "age_not_in_transcript": unstated}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results/test")
    ap.add_argument("--train", default="data/train/cf_full")
    ap.add_argument("--out")
    a = ap.parse_args()
    results = Path(a.results)
    report = {"e2_recall_by_length": recall_by_length(results), "family_words": family_flags(results),
              "training_openers": training_openers(Path(a.train))}
    print(json.dumps(report, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
