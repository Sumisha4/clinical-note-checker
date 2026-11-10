"""Build E1: ACI-Bench expert annotations (plan section 4, Table 2).

Source: amazon-science/acibench-hallucination-annotations (BN et al., Interspeech 2025),
clinical-scribe labels on the human-written ACI-Bench reference notes of 54 visits.

The answer-key rules implemented here are the frozen ones in docs/answer_keys.md.
Run:  python -m notecheck.build_e1
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .transcripts import aci_turns

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/acibench-hallucination-annotations"
LABELS = RAW / "NaturalHallucinationDataset-Labels-open.csv"
OUTPUTS = RAW / "NaturalHallucinationDataset-Outputs-open.csv"
OUT_DIR = ROOT / "data/eval"

ERROR_TYPES = ("Hallucination", "Inference", "Misunderstanding")  # rule E1-1
VALID_TYPES = ERROR_TYPES + ("No Error",)

# The released sentences were split from a JSON dump of the note, so some carry
# fragments such as `", "Physical_Exam": "` in front of the real text.
_SCAFFOLD = re.compile(r'["{},\s]*"([A-Za-z_]+)":\s*"')


def clean_statement(raw: str) -> tuple[str, str | None]:
    """Remove JSON scaffolding. Returns (statement, section key if one was seen)."""
    keys = _SCAFFOLD.findall(raw)
    text = _SCAFFOLD.sub(" ", raw)
    text = re.sub(r'"\s*}\s*$', "", text)       # closing `"}` of the dump
    text = re.sub(r"^\s*{\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text, (keys[-1] if keys else None)


def build() -> dict:
    csv.field_size_limit(10**9)
    with open(OUTPUTS, newline="", encoding="utf-8") as f:
        outputs = {r["file"]: r for r in csv.DictReader(f)}
    with open(LABELS, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    stats = Counter(rows_total=len(rows))
    groups: dict[tuple[str, str], dict] = {}
    order: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in rows:
        et = (r["error_type"] or "").strip()
        if et not in VALID_TYPES:            # rule E1-5: unlabelled rows are dropped
            stats["rows_dropped_unlabelled"] += 1
            continue
        stats["claims"] += 1
        stats["claims_" + et.replace(" ", "_")] += 1
        if et in ERROR_TYPES:
            stats["claims_error"] += 1
            stats["severity_" + ((r["severity"] or "").strip() or "missing")] += 1
        text, section = clean_statement(r["source_sentence"])
        if not re.search(r"[A-Za-z0-9]", text):   # rule E1-6: pure scaffolding
            stats["claims_dropped_scaffolding"] += 1
            if et in ERROR_TYPES:
                raise ValueError(f"scaffolding-only sentence carries an error: {r}")
            continue
        key = (r["file"], text)
        g = groups.get(key)
        if g is None:
            g = groups[key] = {"visit_id": r["file"], "statement": text, "section": section,
                               "n_claims": 0, "errors": []}
            order[r["file"]].append(key)
        g["n_claims"] += 1
        g["section"] = g["section"] or section
        if et in ERROR_TYPES:
            g["errors"].append({
                "claim": (r["claim"] or "").strip(),
                "error_type": et,
                "severity": (r["severity"] or "").strip(),
                "notes": (r["notes"] or "").strip(),
                "notes_recheck": (r["notes_recheck"] or "").strip(),
            })

    statements, transcripts = [], []
    for visit in sorted(order):
        out = outputs[visit]
        # The dump is not valid JSON (unescaped quotes); it is used only to order statements.
        note_ws = re.sub(r"\s+", " ", out["summary"])

        def position(key, _note=note_ws):
            p = _note.find(key[1])
            return p if p >= 0 else len(_note)

        keys = sorted(order[visit], key=lambda k: (position(k), order[visit].index(k)))
        for i, key in enumerate(keys, 1):
            g = groups[key]
            types = [e["error_type"] for e in g["errors"]]
            hard = [e for e in g["errors"] if e["error_type"] != "Inference"]
            item = {
                "id": f"E1-{visit}-{i:03d}",
                "set": "E1",
                "visit_id": visit,
                "note_id": f"{visit}-reference",
                "statement": g["statement"],
                "section": g["section"],
                "n_claims": g["n_claims"],
                "n_error_claims": len(types),
                "errors": g["errors"],
                # rule E1-1 / E1-2
                "is_error": bool(types),
                "is_target": any(e["severity"] == "High" for e in g["errors"]),
                # rule E1-3: the variant without inference
                "inference_only": bool(types) and not hard,
                "is_error_no_inference": bool(hard),
                "is_target_no_inference": any(e["severity"] == "High" for e in hard),
            }
            statements.append(item)
        transcripts.append({"visit_id": visit, "set": "E1", "source": "aci-bench",
                            "turns": aci_turns(out["transcript"])})

    stats["visits"] = len(transcripts)
    stats["statements"] = len(statements)
    stats["statements_error"] = sum(s["is_error"] for s in statements)
    stats["statements_target_high_severity"] = sum(s["is_target"] for s in statements)
    stats["statements_inference_only"] = sum(s["inference_only"] for s in statements)
    stats["statements_error_no_inference"] = sum(s["is_error_no_inference"] for s in statements)
    stats["statements_target_no_inference"] = sum(s["is_target_no_inference"] for s in statements)
    stats["visits_with_target"] = len({s["visit_id"] for s in statements if s["is_target"]})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_jsonl(OUT_DIR / "e1_statements.jsonl", statements)
    _write_jsonl(OUT_DIR / "e1_transcripts.jsonl", transcripts)
    stats.update(write_aci_splits({t["visit_id"] for t in transcripts}))
    return dict(sorted(stats.items()))


def write_aci_splits(e1_visits: set[str]) -> dict:
    """ACI-Bench visits by role (plan section 3): E1 test, development, training pool."""
    ids: dict[str, list[str]] = {}
    for path in sorted((ROOT / "data/raw/aci-bench/data/challenge_data").glob("*.csv")):
        if path.stem.endswith("_metadata"):
            continue
        with open(path, newline="", encoding="utf-8") as f:
            ids[path.stem] = [r["encounter_id"] for r in csv.DictReader(f)]
    every = [i for v in ids.values() for i in v]
    dev = set(ids["valid"])
    if len(every) != len(set(every)) or not e1_visits <= set(ids["train"]) or e1_visits & dev:
        raise ValueError("unexpected ACI-Bench split layout")
    pool = set(every) - e1_visits - dev
    with open(OUT_DIR / "aci_splits.json", "w", encoding="utf-8") as f:
        json.dump({"source": "aci-bench challenge_data", "e1_test_visits": sorted(e1_visits),
                   "development_visits": sorted(dev), "training_pool_visits": sorted(pool)}, f, indent=1)
    return {"aci_visits_total": len(every), "aci_visits_development": len(dev),
            "aci_visits_training_pool": len(pool)}


def _write_jsonl(path: Path, items: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
