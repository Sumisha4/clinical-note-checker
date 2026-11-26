"""Training sources for the counterfactual generator (plan section 3).

Three sources, each read into visits ``{"id", "source", "turns", "note"}`` with turns in the
format of ``transcripts.py``:

    aci        the 133 ACI-Bench training-pool visits (data/eval/aci_splits.json)
    mts        MTS-Dialog, all 1,701 segments (train, validation and both MEDIQA test files; none of
               them is one of our test sets). Each segment is a short dialogue and one note section.
    medsynth   MedSynth, one dialogue-note pair per ICD-10 code (the first by row order), 2,000 of the
               2,037 codes when the near-duplicates are gone. Synthetic SOAP notes, markdown removed.

Any visit whose transcript shares too much text with an E1, E2 or development transcript is dropped
(``near_duplicates``): the share of its 8-word sequences that also occur in those transcripts must be
below 0.2. The raw files come from scripts/fetch_data.sh at fixed revisions.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from .build_e3 import clean_note
from .devset import ROOT, training_pool_rows, words
from .transcripts import aci_turns

RAW = ROOT / "data/raw"
MTS_FILES = ("TrainingSet", "ValidationSet", "TestSet-1-MEDIQA-Chat-2023", "TestSet-2-MEDIQA-Sum-2023")
MEDSYNTH_FILE = RAW / "medsynth/MedSynth_huggingface_final.csv"
SOURCES = ("aci", "mts", "medsynth")
SHINGLE = 8
MAX_SHARED = 0.2

# "Doctor: text" (MTS-Dialog); "[doctor]: text", "[doctor] text" and "**Doctor:** text" (MedSynth)
_SPEAKER = re.compile(r"^\s*(?:\*\*)?(?:\[([A-Za-z][A-Za-z_ ]{0,30}?)\]\s*:?|([A-Za-z][A-Za-z_ ]{0,30}?)\s*:)(?:\*\*)?\s*(.*)$")
_SPEAKER_FIX = {"guest_clinican": "guest_clinician", "gest_family": "guest_family"}


def _csv(path: Path) -> list[dict]:
    csv.field_size_limit(10**9)
    with open(path, newline="", encoding="utf-8") as f:
        return [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]


def labelled_turns(dialogue: str) -> list[dict]:
    """'Doctor: text' or '[doctor]: text' lines; an unlabelled line continues the previous turn."""
    turns: list[dict] = []
    for line in dialogue.replace("\r\n", "\n").split("\n"):
        if not line.strip() or line.strip().startswith("```"):
            continue
        m = _SPEAKER.match(line)
        if m:
            sp = (m.group(1) or m.group(2)).strip().lower().replace(" ", "_")
            turns.append({"speaker": _SPEAKER_FIX.get(sp, sp), "text": m.group(3).strip()})
        elif turns:
            turns[-1]["text"] = (turns[-1]["text"] + " " + line.strip()).strip()
    return [{"n": i, "speaker": t["speaker"], "text": t["text"]} for i, t in enumerate(turns, 1) if t["text"]]


def note_text(note: str) -> str:
    """Markdown removed, and lines that are headers ('Chief Complaint (CC):') dropped."""
    lines = [ln for ln in clean_note(note).split("\n") if not ln.strip().endswith(":")]
    return "\n".join(lines)


def aci() -> list[dict]:
    return [{"id": r["encounter_id"], "source": "aci", "turns": aci_turns(r["dialogue"]), "note": r["note"]}
            for r in training_pool_rows()]


def mts() -> list[dict]:
    out = []
    for name in MTS_FILES:
        tag = {"TrainingSet": "train", "ValidationSet": "valid"}.get(name) or "test" + name.split("-")[1]
        for r in _csv(RAW / f"mts-dialog/MTS-Dialog-{name}.csv"):
            out.append({"id": f"MTS-{tag}-{r['ID']}", "source": "mts", "turns": labelled_turns(r["dialogue"]),
                        "note": r["section_text"]})
    return out


def medsynth() -> list[dict]:
    out, seen, dialogues = [], set(), set()
    for r in _csv(MEDSYNTH_FILE):
        code, d = r["ICD10"].strip(), " ".join(r["Dialogue"].split())
        if code in seen or d in dialogues:          # some codes repeat another code's dialogue verbatim
            continue
        seen.add(code)
        dialogues.add(d)
        out.append({"id": f"MEDSYNTH-{code}", "source": "medsynth", "turns": labelled_turns(r["Dialogue"]),
                    "note": note_text(r["Note"])})
    return out


def _shingles(turns: list[dict]) -> set[tuple]:
    w = words(" ".join(t["text"] for t in turns))
    return {tuple(w[i: i + SHINGLE]) for i in range(len(w) - SHINGLE + 1)}


def protected_shingles() -> set[tuple]:
    """8-word sequences of every E1, E2 and development transcript."""
    out: set[tuple] = set()
    for p in ("eval/e1_transcripts.jsonl", "eval/e2_transcripts.jsonl", "dev/dev_transcripts.jsonl"):
        with open(ROOT / "data" / p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out |= _shingles(json.loads(line)["turns"])
    return out


def near_duplicates(visits: list[dict], protected: set[tuple]) -> set[str]:
    bad = set()
    for v in visits:
        sh = _shingles(v["turns"])
        if sh and len(sh & protected) / len(sh) >= MAX_SHARED:
            bad.add(v["id"])
    return bad


def load(sources: tuple[str, ...] = SOURCES, medsynth_visits: int = 2000) -> tuple[list[dict], dict]:
    """Visits of the chosen sources with near-duplicates removed, and counts per source."""
    protected = protected_shingles()
    visits, counts = [], {}
    for s in sources:
        vs = {"aci": aci, "mts": mts, "medsynth": medsynth}[s]()
        vs = [v for v in vs if len(v["turns"]) >= 2 and v["note"].strip()]
        bad = near_duplicates(vs, protected)
        kept = [v for v in vs if v["id"] not in bad]
        if s == "medsynth":
            kept = kept[:medsynth_visits]
        counts[f"visits_{s}"] = len(kept)
        counts[f"near_duplicates_{s}"] = len(bad)
        visits += kept
    return visits, counts
