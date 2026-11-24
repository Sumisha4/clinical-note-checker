"""Every system on E1 and E2, and the two hypothesis decisions (plan sections 5 and 6).

Score files are read by name from results/test/: <system>_<set>.jsonl. A missing file is reported
and skipped. For each set and system: recall of targets with the top 10% reviewed, with its 95%
bootstrap interval over visits.

Decisions, on recall at 10% and paired bootstrap intervals over visits (stats.py):

    H1  ours - MiniCheck: the interval's lower bound is above 0 on E1 and on E2
    H2  ours - Claude:    the interval's lower bound is above -5 points on E1 and on E2

Each hypothesis must hold on both sets (an intersection-union test), so neither needs a
multiplicity correction. The secondary comparisons (ours against each other baseline, per set)
get Holm-adjusted p-values together.

    python -m notecheck.final_scores --ours checker --out results/test/final_scores.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import stats
from .evaluate import ROOT, _recall10, load_scores, load_statements

RESULTS = ROOT / "results/test"
SETS = ("e1", "e2")
BASELINES = ("claude", "minicheck", "alignscore", "qwen", "lexical")
PRIMARY = {"h1": "minicheck", "h2": "claude"}


def _path(system: str, name: str, results: Path) -> Path:
    return results / f"{system}_{name}.jsonl"


def run(ours: str, baselines=BASELINES, sets=SETS, results: Path = RESULTS, n_boot: int = stats.N_BOOT) -> dict:
    out = {"ours": ours, "n_boot": n_boot, "seed": stats.SEED, "missing": [], "recall_at_10pct": {},
           "comparisons": {}}
    for name in sets:
        st = load_statements(name)
        visits = np.array([s["visit_id"] for s in st])
        target = np.array([bool(s["is_target"]) for s in st])
        scores = {}
        for system in (ours, *baselines):
            p = _path(system, name, results)
            if p.exists():
                scores[system] = load_scores(p, st)
            else:
                out["missing"].append(str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p))
        out["recall_at_10pct"][name] = {
            s: stats.bootstrap_ci(visits, sc, target, _recall10, n_boot) for s, sc in scores.items()}
        if ours not in scores:
            continue
        out["comparisons"][name] = {
            b: stats.paired_bootstrap(visits, scores[ours], scores[b], target, _recall10, n_boot)
            for b in baselines if b in scores}

    def decide(h: str) -> dict:
        per_set = {}
        for name in sets:
            d = out["comparisons"].get(name, {}).get(PRIMARY[h])
            if d is None:
                per_set[name] = None
                continue
            ok = stats.h1_outperforms(d["diff_ci"]) if h == "h1" else stats.h2_non_inferior(d["diff_ci"])
            per_set[name] = {"diff": d["diff"], "diff_ci": d["diff_ci"], "holds": ok}
        complete = all(v is not None for v in per_set.values())
        return {"versus": PRIMARY[h], "per_set": per_set,
                "supported": complete and all(v["holds"] for v in per_set.values()),
                "complete": complete}

    out["h1"], out["h2"] = decide("h1"), decide("h2")

    secondary = [(name, b) for name in sets for b in out["comparisons"].get(name, {})
                 if b != PRIMARY["h1"] and b != PRIMARY["h2"]]
    adj = stats.holm([out["comparisons"][n][b]["p_value"] for n, b in secondary]) if secondary else []
    out["secondary_holm"] = [{"set": n, "versus": b, "diff": out["comparisons"][n][b]["diff"],
                              "p_value": out["comparisons"][n][b]["p_value"], "p_holm": p}
                             for (n, b), p in zip(secondary, adj)]
    return out


def table(rep: dict) -> str:
    sets = list(rep["recall_at_10pct"])
    systems = sorted({s for v in rep["recall_at_10pct"].values() for s in v},
                     key=lambda s: (s != rep["ours"], s))
    f = lambda r: f"{r['value']:.1%} ({r['ci'][0]:.1%} to {r['ci'][1]:.1%})" if r else "not run"
    lines = ["| System | " + " | ".join(s.upper() for s in sets) + " |", "|---|" + "---|" * len(sets)]
    for s in systems:
        lines.append(f"| {s} | " + " | ".join(f(rep["recall_at_10pct"][n].get(s)) for n in sets) + " |")
    for h in ("h1", "h2"):
        d = rep[h]
        state = "supported" if d["supported"] else ("not supported" if d["complete"] else "incomplete")
        parts = [f"{n.upper()} {v['diff'] * 100:+.1f} ({v['diff_ci'][0] * 100:+.1f} to {v['diff_ci'][1] * 100:+.1f})"
                 if v else f"{n.upper()} missing" for n, v in d["per_set"].items()]
        lines.append(f"\n{h.upper()} (ours - {d['versus']}): {state}; " + "; ".join(parts))
    if rep["missing"]:
        lines.append("\nMissing score files: " + ", ".join(rep["missing"]))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ours", required=True, help="system name of our checker's score files")
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    ap.add_argument("--out")
    a = ap.parse_args()
    rep = run(a.ours, results=Path(a.results), n_boot=a.n_boot)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(table(rep))


if __name__ == "__main__":
    main()
