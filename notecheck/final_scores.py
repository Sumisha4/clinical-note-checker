"""Every system on E1 and E2, and the two hypothesis decisions (plan sections 5 and 6).

Score files are read by name from results/test/: <system>_<set>.jsonl. A missing file is reported
and skipped. For each set and system: recall of targets with the top 10% reviewed, with its 95%
bootstrap interval over visits.

Decisions, on recall at 10% and paired bootstrap intervals over visits (stats.py):

    H1  ours - MiniCheck: the interval's lower bound is above 0 on E1 and on E2
    H2  ours - Claude:    the interval's lower bound is above -5 points on E1 and on E2

Each hypothesis must hold on both sets (an intersection-union test), so neither needs a
multiplicity correction. The secondary comparisons (ours against each other baseline on E1 and
E2, and ours against every baseline on E3) get Holm-adjusted p-values together.

E3 (planted errors in model-written notes) is a secondary result, scored as in evaluate_e3:
errors detected with at most 5% of the E3 controls flagged, with intervals over the 111 source
transcripts. It does not enter H1 or H2.

    python -m notecheck.final_scores --ours checker --out results/test/final_scores.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import evaluate_e3, stats
from .evaluate import ROOT, _recall10, load_scores, load_statements

RESULTS = ROOT / "results/test"
SETS = ("e1", "e2")
BASELINES = ("claude", "minicheck", "alignscore", "qwen", "lexical")
PRIMARY = {"h1": "minicheck", "h2": "claude"}


def _path(system: str, name: str, results: Path) -> Path:
    return results / f"{system}_{name}.jsonl"


def run_e3(ours: str, baselines=BASELINES, results: Path = RESULTS, n_boot: int = stats.N_BOOT) -> dict:
    """Every system on E3: detection at 5% false flags (with interval), by type, by note model;
    ours against each baseline as a paired difference in detection."""
    st = evaluate_e3.load_statements()
    err = np.array([bool(s["is_error"]) for s in st])
    visits = np.array([s["base_visit"] for s in st])
    out = {"systems": {}, "comparisons": {}, "missing": []}
    scores = {}
    for system in (ours, *baselines):
        p = _path(system, "e3", results)
        if not p.exists():
            out["missing"].append(str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p))
            continue
        scores[system] = load_scores(p, st)
        r = evaluate_e3.report(st, scores[system], n_boot=n_boot)
        out["systems"][system] = {k: r[k] for k in ("detected_at_5pct", "recall_at_10pct", "false_flag_rate",
                                                    "pr_area", "by_type", "by_model")}
    if ours in scores:
        out["comparisons"] = {b: stats.paired_bootstrap(visits, scores[ours], scores[b], err,
                                                        evaluate_e3.detected_at_5pct, n_boot)
                              for b in baselines if b in scores}
    return out


def run(ours: str, baselines=BASELINES, sets=SETS, results: Path = RESULTS, n_boot: int = stats.N_BOOT,
        e3: bool = True) -> dict:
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

    comps = {name: out["comparisons"].get(name, {}) for name in sets}
    secondary = [(name, b) for name in sets for b in comps[name]
                 if b != PRIMARY["h1"] and b != PRIMARY["h2"]]
    if e3:
        out["e3"] = run_e3(ours, baselines, results, n_boot)
        out["missing"] += out["e3"]["missing"]
        comps["e3"] = out["e3"]["comparisons"]
        secondary += [("e3", b) for b in comps["e3"]]
    adj = stats.holm([comps[n][b]["p_value"] for n, b in secondary]) if secondary else []
    out["secondary_holm"] = [{"set": n, "versus": b, "diff": comps[n][b]["diff"],
                              "p_value": comps[n][b]["p_value"], "p_holm": p}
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
    if rep.get("e3", {}).get("systems"):
        e3 = rep["e3"]["systems"]
        types = sorted({t for r in e3.values() for t in r["by_type"]})
        lines.append("\nE3, errors detected with at most 5% of controls flagged:\n")
        lines.append("| System | All | " + " | ".join(t.replace("_", " ") for t in types) + " |")
        lines.append("|---|---|" + "---|" * len(types))
        for s in sorted(e3, key=lambda s: (s != rep["ours"], s)):
            r = e3[s]
            lines.append(f"| {s} | {f(r['detected_at_5pct'])} | " + " | ".join(
                f"{r['by_type'][t]['detected']} of {r['by_type'][t]['n']}" for t in types) + " |")
    if rep["missing"]:
        lines.append("\nMissing score files: " + ", ".join(rep["missing"]))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ours", required=True, help="system name of our checker's score files")
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    ap.add_argument("--no-e3", action="store_true", help="E1 and E2 only")
    ap.add_argument("--out")
    a = ap.parse_args()
    rep = run(a.ours, results=Path(a.results), n_boot=a.n_boot, e3=not a.no_e3)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(table(rep))


if __name__ == "__main__":
    main()
