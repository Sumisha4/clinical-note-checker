"""ANLI as checker training data (experiment 1, the "training data" comparison).

    python -m notecheck.checker.anli --out-dir data/train          # writes anli_statements.jsonl, ...
    python -m notecheck.checker.anli --match data/train/cf_full    # size-matched sample + cf_full mix

Adversarial NLI (Nie et al., 2020; Hugging Face ``facebook/anli``), rounds R1 to R3, all training
examples. Each premise becomes a one-turn "transcript" (speaker ``passage``) and each hypothesis a
"statement", in the same file format as ``data/train/pilot_*`` and ``cf_*``, so ``checker.data.load``
and ``checker.train`` read it unchanged. Labels follow the checker's question ("is this statement
supported?"): entailment -> supported (control); neutral and contradiction -> not supported (error),
as a statement the transcript does not mention is an error for a clinical note too.

Hypotheses that share a premise share a base visit, so the held-out split never puts the same
premise on both sides.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

LABELS = {0: "control", 1: "anli_neutral", 2: "anli_contradiction"}     # facebook/anli label ids
ROUNDS = ("train_r1", "train_r2", "train_r3")


def convert(rows: list[dict]) -> tuple[list[dict], list[dict], dict]:
    """ANLI rows {uid, premise, hypothesis, label} -> statements, transcripts, counts."""
    statements, transcripts, seen = [], [], set()
    counts: Counter = Counter()
    for r in rows:
        if r["label"] not in LABELS:
            continue
        pid = "ANLI-" + hashlib.sha1(r["premise"].encode()).hexdigest()[:12]
        if pid not in seen:
            seen.add(pid)
            transcripts.append({"visit_id": pid, "set": "ANLI", "base_visit": pid, "source": "anli",
                                "turns": [{"n": 1, "speaker": "passage", "text": r["premise"].strip()}]})
        kind = LABELS[r["label"]]
        statements.append({"id": f"ANLI-{r['uid']}", "set": "ANLI", "visit_id": pid, "base_visit": pid,
                           "source": "anli", "statement": r["hypothesis"].strip(), "is_error": kind != "control",
                           "error_type": kind})
        counts[kind] += 1
    counts.update(statements=len(statements), premises=len(transcripts),
                  errors=sum(s["is_error"] for s in statements))
    return statements, transcripts, dict(sorted(counts.items()))


def sample(statements: list[dict], transcripts: list[dict], n: int, seed: int) -> tuple[list[dict], list[dict]]:
    """A random sample of n statements (fixed seed) and the premises they use, in file order."""
    keep = set(random.Random(seed).sample(range(len(statements)), n))
    st = [s for i, s in enumerate(statements) if i in keep]
    used = {s["visit_id"] for s in st}
    return st, [t for t in transcripts if t["visit_id"] in used]


def _read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _write(out: Path, tag: str, statements: list[dict], transcripts: list[dict], counts: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, items in ((f"{tag}_statements.jsonl", statements), (f"{tag}_transcripts.jsonl", transcripts)):
        with open(out / name, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")
    (out / f"{tag}_counts.json").write_text(json.dumps(counts, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default="data/train")
    ap.add_argument("--revision", help="facebook/anli dataset revision (commit); default: the current one")
    ap.add_argument("--match", help="size-matched runs (experiment 1): prefix of a training set, e.g. "
                    "data/train/cf_full; writes anli_matched_* (an ANLI sample of the same size, read from "
                    "<out-dir>/anli_*) and <name>_anli_* (that set plus the sample)")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed for --match")
    a = ap.parse_args()
    out = Path(a.out_dir)

    if a.match:
        base = Path(a.match)
        cf_st, cf_tr = _read(Path(f"{base}_statements.jsonl")), _read(Path(f"{base}_transcripts.jsonl"))
        an_st, an_tr = _read(out / "anli_statements.jsonl"), _read(out / "anli_transcripts.jsonl")
        st, tr = sample(an_st, an_tr, len(cf_st), a.seed)
        info = {"sampled_from": str(out / "anli_statements.jsonl"), "seed": a.seed, "matched_to": str(base),
                "statements": len(st), "premises": len(tr), "errors": sum(s["is_error"] for s in st)}
        _write(out, "anli_matched", st, tr, info)
        both = f"{base.name}_anli"
        _write(out, both, cf_st + st, cf_tr + tr,
               {**info, "statements": len(cf_st) + len(st), "from_matched_set": len(cf_st), "from_anli": len(st),
                "errors": sum(s["is_error"] for s in cf_st + st)})
        print(json.dumps(info, indent=1), f"\nwrote anli_matched_* and {both}_* to {out}")
        return

    from datasets import load_dataset
    ds = load_dataset("facebook/anli", revision=a.revision)
    rows = [dict(r, round=split) for split in ROUNDS for r in ds[split]]
    statements, transcripts, counts = convert(rows)
    counts.update(source="facebook/anli", revision=a.revision or "default", rounds=list(ROUNDS),
                  per_round={s: ds[s].num_rows for s in ROUNDS})
    _write(out, "anli", statements, transcripts, counts)
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
