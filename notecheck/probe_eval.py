"""Score systems on the shortcut probe (experiment 3; data from notecheck.probe).

Each system is judged at its development operating point: the threshold at which it flags at
most 5% of development controls (dev_eval.threshold_at), so the probe asks how the same checker,
used as it would be, behaves when a shortcut and the label disagree. Per system:

    original_flagged   probe sentences flagged with their own transcript (false flags; near 5%)
    swap_flagged       flagged with another visit's transcript (should be high: the evidence is gone)
    swap_higher        share whose score rises when the evidence is removed (ties count half);
                       needs no threshold. 0.5 means the checker ignores the transcript.
    neutral_flagged    flagged after the carrying turn was paraphrased (should stay near original)
    neutral_excess     neutral_flagged - original_flagged: false flags caused by the edit alone
    neutral_higher     share whose score rises after the paraphrase (ties count half); 0.5 means
                       the edit alone does not move the score
    overlap            on the development set, split at the median word overlap (the share of a
                       sentence's content words missing from its transcript, LexicalScorer): errors
                       detected and controls flagged in the high- and low-overlap halves. A
                       word-matching checker misses errors that reuse the transcript's words and
                       flags correct sentences worded differently from the transcript.

Intervals: 95% bootstrap over the 20 visits (stats.bootstrap_ci, the resampling of the main results).

    python -m notecheck.probe_eval --system minicheck results/dev/minicheck_dev.jsonl runs/probe/minicheck.jsonl \
        --system claude results/dev/claude_v2.jsonl runs/probe/claude.jsonl --out runs/probe/report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import stats
from .baselines.common import load_items, read_jsonl
from .baselines.factcheckers import LexicalScorer
from .dev_eval import DEV, threshold_at
from .devset import ROOT

PROBE = ROOT / "data/probe/probe_statements.jsonl"
DEV_TRANSCRIPTS = ROOT / "data/dev/dev_transcripts.jsonl"


def _scores(path: str | Path, ids: list[str], what: str) -> np.ndarray:
    got = {r["id"]: float(r["score"]) for r in read_jsonl(path)}
    missing = [i for i in ids if i not in got]
    if missing:
        raise ValueError(f"{len(missing)} {what} statements unscored in {path}, e.g. {missing[0]}")
    return np.array([got[i] for i in ids])


def _higher(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a > b) + 0.5 * (a == b)


def _ci(visits: np.ndarray, per_item: np.ndarray, n_boot: int) -> dict:
    """Mean of a per-sentence quantity, with a bootstrap interval over visits."""
    r = stats.bootstrap_ci(visits, per_item, np.ones(len(per_item), bool), lambda s, _: float(np.mean(s)),
                           n_boot=n_boot)
    return {"value": r["value"], "ci": r["ci"]}


def overlap_split(dev: list[dict]) -> np.ndarray:
    """True where a development sentence's words overlap its transcript at least as much as the
    median sentence's (missing-word share at or below the median)."""
    lex = LexicalScorer()
    score = {}
    for v in load_items(DEV, DEV_TRANSCRIPTS):
        for s, r in zip(v["statements"], lex.score([x["statement"] for x in v["statements"]], v["transcript"])):
            score[s["id"]] = r["score"]
    missing = np.array([score[s["id"]] for s in dev])
    return missing <= np.median(missing)


def report(dev: list[dict], dev_scores: np.ndarray, probe: dict[str, list[dict]], probe_scores: dict[str, np.ndarray],
           full_overlap: np.ndarray, n_boot: int = stats.N_BOOT) -> dict:
    err = np.array([s["is_error"] for s in dev])
    t = threshold_at(dev_scores[~err])
    visits = np.array([s["base_visit"] for s in probe["original"]])
    o, w, n = (probe_scores[c] for c in ("original", "swap", "neutral"))
    out = {"threshold": t, "sentences": len(o), "visits": len(set(visits))}
    for name, per_item in (("original_flagged", o > t), ("swap_flagged", w > t), ("swap_higher", _higher(w, o)),
                           ("neutral_flagged", n > t), ("neutral_excess", (n > t).astype(float) - (o > t)),
                           ("neutral_higher", _higher(n, o))):
        out[name] = _ci(visits, per_item.astype(float), n_boot)
    flagged = dev_scores > t
    out["overlap"] = {
        "errors_high_overlap": {"n": int((err & full_overlap).sum()), "detected": int((flagged & err & full_overlap).sum())},
        "errors_low_overlap": {"n": int((err & ~full_overlap).sum()), "detected": int((flagged & err & ~full_overlap).sum())},
        "controls_high_overlap": {"n": int((~err & full_overlap).sum()),
                                       "flagged": int((flagged & ~err & full_overlap).sum())},
        "controls_low_overlap": {"n": int((~err & ~full_overlap).sum()), "flagged": int((flagged & ~err & ~full_overlap).sum())},
    }
    return out


def split_probe(rows: list[dict]) -> dict[str, list[dict]]:
    """Probe statements by condition, each list in the same sentence order."""
    by = {c: {r["sentence_id"]: r for r in rows if r["probe"] == c} for c in ("original", "swap", "neutral")}
    ids = sorted(by["original"])
    if any(sorted(v) != ids for v in by.values()):
        raise ValueError("probe conditions are not paired: every sentence needs original, swap and neutral")
    return {c: [by[c][i] for i in ids] for c in by}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--system", nargs=3, action="append", required=True, metavar=("NAME", "DEV_SCORES", "PROBE_SCORES"))
    ap.add_argument("--probe", default=str(PROBE))
    ap.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    ap.add_argument("--out")
    a = ap.parse_args()

    dev = read_jsonl(DEV)
    probe = split_probe(read_jsonl(a.probe))
    full = overlap_split(dev)
    res = {}
    for name, dev_path, probe_path in a.system:
        ds = _scores(dev_path, [s["id"] for s in dev], "development")
        ps = {c: _scores(probe_path, [s["id"] for s in rows], "probe") for c, rows in probe.items()}
        res[name] = report(dev, ds, probe, ps, full, a.n_boot)
    cols = ("original_flagged", "swap_flagged", "swap_higher", "neutral_flagged", "neutral_excess", "neutral_higher")
    print(f"{'system':14}" + "".join(f"{c:>18}" for c in cols))
    for name, r in res.items():
        print(f"{name:14}" + "".join(f"{100 * r[c]['value']:>17.1f}%" for c in cols))
    print("\noverlap (development set): errors detected | controls flagged, high and low word overlap with the transcript")
    for name, r in res.items():
        ov = r["overlap"]
        print(f"{name:14} errors {ov['errors_high_overlap']['detected']}/{ov['errors_high_overlap']['n']} high, "
              f"{ov['errors_low_overlap']['detected']}/{ov['errors_low_overlap']['n']} low | controls "
              f"{ov['controls_high_overlap']['flagged']}/{ov['controls_high_overlap']['n']} high, "
              f"{ov['controls_low_overlap']['flagged']}/{ov['controls_low_overlap']['n']} low")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
