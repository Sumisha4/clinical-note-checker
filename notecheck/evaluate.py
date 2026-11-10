"""Score a system's ranking on E1 or E2 (the outcome evaluation of plan sections 5 and 6).

A system output is a JSONL file with one line per statement:
    {"id": "<statement id>", "score": <number, higher = more likely wrong>}
Every statement of the set must be scored exactly once.

    python -m notecheck.evaluate --set e1 --scores runs/ours_e1.jsonl
    python -m notecheck.evaluate --set e1 --scores runs/ours_e1.jsonl --versus runs/minicheck_e1.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import metrics, stats

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data/eval"
MANIFEST = EVAL / "MANIFEST.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_statements(name: str, verify: bool = True) -> list[dict]:
    path = EVAL / f"{name.lower()}_statements.jsonl"
    if verify:
        frozen = json.loads(MANIFEST.read_text())["files"][path.name]["sha256"]
        if sha256(path) != frozen:
            raise RuntimeError(f"{path.name} does not match the frozen answer key in MANIFEST.json")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_scores(path: str | Path, statements: list[dict]) -> np.ndarray:
    scores: dict[str, float] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["id"] in scores:
                    raise ValueError(f"{path}: statement {r['id']} scored twice")
                scores[r["id"]] = float(r["score"])
    ids = [s["id"] for s in statements]
    missing = [i for i in ids if i not in scores]
    extra = set(scores) - set(ids)
    if missing or extra:
        raise ValueError(f"{path}: {len(missing)} statements unscored, {len(extra)} unknown ids")
    return np.array([scores[i] for i in ids])


def variants(name: str, statements: list[dict]) -> dict[str, dict]:
    """Named (keep-mask, target, error) views of a set; the first one is the primary."""
    n = len(statements)
    col = lambda k: np.array([bool(s[k]) for s in statements])
    out = {"primary": {"keep": np.ones(n, bool), "target": col("is_target"), "error": col("is_error")}}
    if name.lower() == "e1":
        # rule E1-3: statements whose only error is an inference are left out
        out["no_inference"] = {"keep": ~col("inference_only"),
                               "target": col("is_target_no_inference"),
                               "error": col("is_error_no_inference")}
    return out


def _recall10(s, t):
    return metrics.review_budget_recall(s, t, metrics.PRIMARY_BUDGET_PCT)


def report(name: str, statements: list[dict], scores: np.ndarray, versus: np.ndarray | None = None,
           n_boot: int = stats.N_BOOT, seed: int = stats.SEED) -> dict:
    visits = np.array([s["visit_id"] for s in statements])
    out = {"set": name.upper(), "n_boot": n_boot, "seed": seed, "variants": {}}
    for vname, v in variants(name, statements).items():
        k, tgt, err = v["keep"], v["target"][v["keep"]], v["error"][v["keep"]]
        sc, vis = scores[k], visits[k]
        n, nt = int(k.sum()), int(tgt.sum())
        r = {
            "statements": n,
            "targets": nt,
            "errors": int(err.sum()),
            "reviewed_at_10pct": metrics.budget_k(n, metrics.PRIMARY_BUDGET_PCT),
            "max_recall_at_10pct": metrics.max_recall(n, nt),
            "recall_at_10pct": stats.bootstrap_ci(vis, sc, tgt, _recall10, n_boot, seed),
            "recall_curve_pct_0_to_30": metrics.recall_curve(sc, tgt).tolist(),
            "pr_area_targets": metrics.average_precision(sc, tgt),
            "pr_area_all_errors": metrics.average_precision(sc, err),
        }
        if versus is not None:
            d = stats.paired_bootstrap(vis, sc, versus[k], tgt, _recall10, n_boot, seed)
            d["h1_interval_excludes_zero"] = stats.h1_outperforms(d["diff_ci"])
            d["h2_lower_bound_above_minus_5_points"] = stats.h2_non_inferior(d["diff_ci"])
            r["recall_at_10pct_vs"] = d
        out["variants"][vname] = r
    return out


def clinician_ceiling(statements: list[dict], scores: np.ndarray | None = None) -> dict:
    """E2 human ceiling: each clinician against the majority (>= 3) of the other four.

    If ``scores`` is given, the checker is compared with the same leave-one-out keys,
    flagging as many statements as that clinician did (its top-ranked ones).
    """
    evs = sorted(statements[0]["marks"])
    inc = np.array([[s["marks"][e]["incorrect"] for e in evs] for s in statements])
    out = {}
    for j, e in enumerate(evs):
        key = (inc.sum(axis=1) - inc[:, j]) >= 3
        row = {"clinician": metrics.binary_prf(inc[:, j], key)}
        if scores is not None:
            k = int(inc[:, j].sum())
            hits = float(metrics.expected_hits_at(scores, key, [k])[0])
            row["checker_same_number_flagged"] = {
                "flagged": k, "targets": int(key.sum()),
                "precision": hits / k if k else float("nan"),
                "recall": hits / int(key.sum()) if key.any() else float("nan"),
            }
        out[e] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True, choices=["e1", "e2"])
    ap.add_argument("--scores", required=True)
    ap.add_argument("--versus", help="scores of the system to compare against (paired bootstrap)")
    ap.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    ap.add_argument("--out", help="write the JSON report here as well as printing it")
    a = ap.parse_args()
    st = load_statements(a.set)
    sc = load_scores(a.scores, st)
    vs = load_scores(a.versus, st) if a.versus else None
    rep = report(a.set, st, sc, vs, a.n_boot)
    if a.set == "e2":
        rep["clinician_ceiling"] = clinician_ceiling(st, sc)
    text = json.dumps(rep, indent=2)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
