"""Edge-case breakdown on E1 and E2 (plan section 7). POST HOC: written 3 December 2026,
after every test score was in, from the committed score files; no system is run again.

As in error_analysis.py, each system ranks the whole test set once and the top 10% are
"reviewed"; a group's recall is the share of its target sentences inside that reviewed set
(ties in expectation). Groups are found by word matching, so they are approximate:

    negation          target sentence contains one negation cue (NEG below)
    double negation   two or more cues
    no negation       none
    short / long transcript   visit's transcript below / at or above the set's median word count
    self-correction   visit's transcript contains a correction phrase (CORR below)
    inference         E1 only: target whose only error claims are inferences
    without inference E1 only: the frozen no-inference variant of the answer key (rule E1-3)

Not analysable here, reported as such: more than two speakers (every E1 and E2 transcript
has exactly two speaker labels), brand-name drugs (no drug lexicon in the repository), and
British note style (all of E2 is British; that is the E1-versus-E2 contrast itself).

    python -m notecheck.edge_cases --out results/test/edge_cases.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .metrics import PRIMARY_BUDGET_PCT, budget_k, expected_hits_at

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = {"ours": "checker_cf_full", "claude": "claude", "minicheck": "minicheck",
           "qwen": "qwen", "alignscore": "alignscore", "lexical": "lexical"}
NEG = re.compile(r"\b(no|not|denies|denied|deny|without|negative|never|none|neither|nor)\b|n't\b", re.I)
CORR = re.compile(r"\b(i mean|sorry,? i mean|actually,? no|no,? wait|let me correct|correction|i meant)\b", re.I)


def read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open()]


def groups(name: str, st: list[dict], tr: dict[str, list[dict]]) -> dict[str, np.ndarray]:
    words = {v: sum(len(t["text"].split()) for t in turns) for v, turns in tr.items()}
    med = float(np.median(list(words.values())))
    corr = {v for v, turns in tr.items() if any(CORR.search(t["text"]) for t in turns)}
    tgt = np.array([s["is_target"] for s in st])
    nneg = np.array([len(NEG.findall(s["statement"])) for s in st])
    g = {
        "all targets": tgt,
        "no negation": tgt & (nneg == 0),
        "negation (one cue)": tgt & (nneg == 1),
        "double negation (2+ cues)": tgt & (nneg >= 2),
        "short transcript": tgt & np.array([words[s["visit_id"]] < med for s in st]),
        "long transcript": tgt & np.array([words[s["visit_id"]] >= med for s in st]),
        "self-correction phrase in transcript": tgt & np.array([s["visit_id"] in corr for s in st]),
        "no self-correction phrase": tgt & np.array([s["visit_id"] not in corr for s in st]),
    }
    if name == "e1":
        g["inference only"] = tgt & np.array([bool(s["inference_only"]) for s in st])
    meta = {"median_transcript_words": med, "visits_with_correction_phrase": len(corr), "visits": len(tr)}
    return g, meta


def recall(scores: np.ndarray, mask: np.ndarray) -> float | None:
    if not mask.sum():
        return None
    k = budget_k(len(scores), PRIMARY_BUDGET_PCT)
    return float(expected_hits_at(scores, mask, [k])[0] / mask.sum())


def no_inference(scores: np.ndarray, st: list[dict]) -> dict:
    keep = np.array([not s["inference_only"] for s in st])
    tgt = np.array([bool(s["is_target_no_inference"]) for s in st])[keep]
    return {"n": int(tgt.sum()), "recall": recall(scores[keep], tgt)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/test/edge_cases.json")
    a = ap.parse_args()
    out = {"post_hoc": True, "budget_pct": PRIMARY_BUDGET_PCT, "sets": {}}
    for name in ("e1", "e2"):
        st = read(ROOT / f"data/eval/{name}_statements.jsonl")
        tr = {t["visit_id"]: t["turns"] for t in read(ROOT / f"data/eval/{name}_transcripts.jsonl")}
        g, meta = groups(name, st, tr)
        res = {"meta": meta, "n": {k: int(m.sum()) for k, m in g.items()}, "recall": {}}
        for sysname, stem in SYSTEMS.items():
            sc = {r["id"]: r["score"] for r in read(ROOT / f"results/test/{stem}_{name}.jsonl")}
            scores = np.array([sc[s["id"]] for s in st], dtype=float)
            res["recall"][sysname] = {k: recall(scores, m) for k, m in g.items()}
            if name == "e1":
                res["recall"][sysname]["without inference (answer-key variant)"] = no_inference(scores, st)
        out["sets"][name] = res
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    for name, res in out["sets"].items():
        print(name, res["meta"])
        for k, n in res["n"].items():
            print(f"  {k:40s} n={n:4d} " + " ".join(f"{s}={100*res['recall'][s][k]:5.1f}" if res['recall'][s][k] is not None else f"{s}=  -  " for s in SYSTEMS))
        if name == "e1":
            print("  without inference:", {s: res["recall"][s]["without inference (answer-key variant)"] for s in SYSTEMS})


if __name__ == "__main__":
    main()
