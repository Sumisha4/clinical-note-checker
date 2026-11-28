"""Shortcut probe (experiment 3): does a checker judge a sentence for the right reason?

Built from the 20 development visits only: their reference notes and original, unedited
transcripts (ACI-Bench valid split, the source of data/dev/; data/dev/ itself is not changed).
No E1, E2 or training visit is used.

Each probe sentence is a reference-note sentence carried by one turn: at least two of its
content words occur in that turn and in no other (counterfactual.evidence_turn, the generator's
strict check). Generic sentences such as "the patient agrees with the plan" are left out, since
any visit may support them. Each sentence appears in three conditions:

    original  the visit's own transcript. Supported: the baseline for the other two.
    swap      the next development visit's transcript (sorted, cyclic). The evidence is gone,
              so the sentence should be flagged. A checker that rates the sentence by itself,
              without reading the transcript, does not flag it.
    neutral   the carrying turn paraphrased, facts kept. Still supported. A checker that learned
              "an edited turn means an error" from the counterfactual data flags it: the
              shortcut that the neutral edits of the training data are meant to remove
              (experiment 2).

The neutral rewrites use the generator's own prompt, rewriting model and rule checks
(counterfactual.prompt, check, HFRewriter), so a probe edit looks like a training edit. Each
neutral transcript carries a single sentence and differs from the original in that one turn.
A sentence whose rewrite fails every attempt is dropped from all three conditions, so the
conditions are always paired. The probe allows more attempts than the generator (ATTEMPTS below):
the checks are the same, only the number of tries differs.

A word-overlap probe needs no new data; probe_eval computes it on the development set.

    python -m notecheck.probe --dry-run                       # counts and the first prompt; no model
    python -m notecheck.probe --model meta-llama/Llama-3.3-70B-Instruct --cache runs/probe/cache.jsonl
    python -m notecheck.probe --cache runs/probe/cache.jsonl  # rebuild from cached replies only

Needs data/raw/aci-bench (scripts/fetch_data.sh). Output: data/probe/probe_statements.jsonl,
probe_transcripts.jsonl, probe_counts.json. Each statement carries "probe" (the condition) and
"sentence_id", shared by the three conditions of one sentence.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from .baselines.common import read_jsonl
from .counterfactual import _key, _read_cache, check, clean, evidence_turn, prompt
from .devset import ROOT, SOURCE, note_sentences
from .transcripts import aci_turns

DEV_TRANSCRIPTS = ROOT / "data/dev/dev_transcripts.jsonl"
OUT_DIR = ROOT / "data/probe"
TAG = "PROBE"
CONDITIONS = ("original", "swap", "neutral")
# A paraphrase keeps everything the turn says, so it is about as long. The generator's 300-token cap
# would cut off development turns (up to about 670 words); a cut-off turn is a different surface cue
# from an edited one, so the cap is raised and a reply under MIN_LENGTH of the original is rejected.
MAX_NEW_TOKENS = 1200
MIN_LENGTH = 0.6
# The generator tries 3 times (first greedy, then sampled). On ACI turns it kept only 412 of 1,526
# neutral rewrites (data/train/cf_aci_counts.json), most rejected as "negation changed": the check
# counts yes, yeah and no, and a paraphrase of a long spoken turn drops some of them. The probe has
# only 280 sentences, so it samples more often instead of loosening the check; every accepted
# rewrite passes exactly the check a training edit passes.
ATTEMPTS = 8


def dev_visits(source: Path = SOURCE, dev_transcripts: Path = DEV_TRANSCRIPTS) -> list[dict]:
    """The development visits, {"id", "turns", "note"}, sorted by id."""
    ids = {t["base_visit"] for t in read_jsonl(dev_transcripts)}
    csv.field_size_limit(10**9)
    with open(source, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["encounter_id"] in ids]
    if len(rows) != len(ids):
        raise ValueError(f"expected {len(ids)} development visits in {source}, found {len(rows)}")
    return [{"id": r["encounter_id"], "turns": aci_turns(r["dialogue"]), "note": r["note"]}
            for r in sorted(rows, key=lambda r: r["encounter_id"])]


def carried_sentences(visits: list[dict]) -> list[dict]:
    """Neutral rewrite tasks, in the generator's task format, one per carried note sentence."""
    tasks = []
    for v in visits:
        for k, s in enumerate(note_sentences(v["note"]), 1):
            ev = evidence_turn(s, v["turns"])
            if ev:
                tasks.append({"visit": v["id"], "type": "neutral", "j": f"{v['id']}-s{k:02d}", "statement": s,
                              "turn": ev[0], "unique": ev[1]})
    return tasks


def rewrite_all(tasks: list[dict], turns_of: dict[str, list[dict]], rewriter, cache_path: Path | None,
                stats: Counter, attempts: int = ATTEMPTS) -> dict[str, dict]:
    """Rewrite each task's turn until a rewrite passes the generator's neutral check, as
    counterfactual.generate does. Returns accepted rewrites by task id ("j"). With rewriter None,
    cached replies only."""
    cache = _read_cache(cache_path)
    accepted: dict[str, dict] = {}
    pending = list(tasks)
    out = open(cache_path, "a", encoding="utf-8") if cache_path and rewriter is not None else None
    try:
        for attempt in range(attempts):
            need = [t for t in pending if _key(t, attempt) not in cache]
            if need and rewriter is not None:
                replies = rewriter.rewrite([prompt(t, turns_of[t["visit"]]) for t in need], attempt)
                for t, r in zip(need, replies):
                    cache[_key(t, attempt)] = r
                    out.write(json.dumps({"key": _key(t, attempt), "visit": t["visit"], "type": t["type"],
                                          "attempt": attempt, "reply": r}, ensure_ascii=False) + "\n")
                out.flush()
            still = []
            for t in pending:
                reply = cache.get(_key(t, attempt))
                if reply is None:
                    still.append(t)
                    continue
                old = turns_of[t["visit"]][t["turn"]]
                new = clean(reply, old["speaker"])
                why = check(t, old["text"], new)
                if why is None and len(new) < MIN_LENGTH * len(old["text"]):
                    why = "shorter than the original turn"
                if why is None:
                    accepted[t["j"]] = {**t, "new_text": new, "attempt": attempt}
                else:
                    stats[f"rejected:{why}"] += 1
                    still.append(t)
            pending = still
    finally:
        if out:
            out.close()
    stats["dropped_no_rewrite"] = len(pending)
    return accepted


def build(visits: list[dict], rewriter=None, cache_path: Path | None = None,
          attempts: int = ATTEMPTS) -> tuple[list, list, dict]:
    tasks = carried_sentences(visits)
    turns_of = {v["id"]: v["turns"] for v in visits}
    ids = [v["id"] for v in visits]
    partner = {b: ids[(i + 1) % len(ids)] for i, b in enumerate(ids)}
    stats = Counter(visits=len(visits), carried_sentences=len(tasks), attempts=attempts)
    accepted = rewrite_all(tasks, turns_of, rewriter, cache_path, stats, attempts)

    statements, transcripts = [], []
    for v in ids:                                    # one original and one swap transcript per visit
        transcripts.append({"visit_id": f"{v}~original", "set": TAG, "base_visit": v, "probe": "original",
                            "turns": turns_of[v]})
        transcripts.append({"visit_id": f"{v}~swap", "set": TAG, "base_visit": v, "probe": "swap",
                            "transcript_of": partner[v], "turns": turns_of[partner[v]]})
    for t in tasks:
        a = accepted.get(t["j"])
        if not a:
            continue
        v, i, sid = t["visit"], t["turn"], t["j"]
        edited = [dict(x) for x in turns_of[v]]
        edited[i]["text"] = a["new_text"]
        desc = f"turn {i + 1} paraphrased (neutral)"
        transcripts.append({"visit_id": f"{sid}~neutral", "set": TAG, "base_visit": v, "probe": "neutral",
                            "edit": desc, "original_turn": turns_of[v][i]["text"], "turns": edited})
        for cond, vid, is_error in (("original", f"{v}~original", False), ("swap", f"{v}~swap", True),
                                    ("neutral", f"{sid}~neutral", False)):
            statements.append({"id": f"{TAG}-{sid}-{cond}", "set": TAG, "visit_id": vid, "base_visit": v,
                               "sentence_id": sid, "statement": t["statement"], "is_error": is_error,
                               "error_type": cond, "probe": cond, "evidence_turns": [i + 1],
                               **({"edit": desc} if cond == "neutral" else {})})
        stats["sentences"] += 1
        stats[f"accepted_attempt{a['attempt']}"] += 1
    stats["statements"] = len(statements)
    return statements, transcripts, dict(sorted(stats.items()))


def write(statements: list[dict], transcripts: list[dict], counts: dict, out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, items in (("probe_statements.jsonl", statements), ("probe_transcripts.jsonl", transcripts)):
        with open(out_dir / name, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")
    (out_dir / "probe_counts.json").write_text(json.dumps(counts, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", help="rewriting model: the generator's (meta-llama/Llama-3.3-70B-Instruct). "
                                    "Omit to build from cached replies only")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--attempts", type=int, default=ATTEMPTS, help="rewrites tried per sentence (first greedy)")
    ap.add_argument("--cache", default="runs/probe/cache.jsonl")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--dry-run", action="store_true", help="print counts and the first prompt; write nothing")
    a = ap.parse_args()

    visits = dev_visits()
    if a.dry_run:
        tasks = carried_sentences(visits)
        print(f"{len(visits)} visits, {len(tasks)} carried sentences: up to {3 * len(tasks)} probe statements")
        turns = {v["id"]: v["turns"] for v in visits}
        for m in prompt(tasks[0], turns[tasks[0]["visit"]]):
            print(f"--- {m['role']}\n{m['content']}")
        return
    cache = Path(a.cache)
    rewriter = None
    if a.model:
        from .counterfactual import HFRewriter
        cache.parent.mkdir(parents=True, exist_ok=True)
        rewriter = HFRewriter(a.model, load_in_4bit=not a.no_4bit, batch_size=a.batch_size,
                              max_new_tokens=MAX_NEW_TOKENS)
    st, tr, counts = build(visits, rewriter, cache, a.attempts)
    old = Path(a.out_dir) / "probe_counts.json"
    counts["rewriter"] = a.model or (json.loads(old.read_text()).get("rewriter") if old.exists() else None)
    write(st, tr, counts, Path(a.out_dir))
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
