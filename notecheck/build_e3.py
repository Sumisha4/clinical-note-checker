"""Build test set E3: planted errors in model-written notes (plan section 4).

Input is the notes written by ``write_notes`` for the 111 transcripts of E1 and E2. For each
note the fixed templates of ``devset`` edit the transcript so that one note sentence becomes
unsupported; sentences sharing no content word with the edited turn are the controls. A sentence
is eligible only if its key term or number occurs in exactly one turn, so it was supported before
the edit. The labels are known by construction. The attribution template is stricter than the
development-set one (see ``t_attribution_strict``).

    python -m notecheck.build_e3 --notes data/e3/notes_claude.jsonl --notes data/e3/notes_qwen.jsonl \
        --notes data/e3/notes_gemma.jsonl

Writes data/e3/e3_statements.jsonl, e3_transcripts.jsonl and e3_counts.json. Build once, commit,
and do not rebuild after any checker has been run on it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from .devset import (CONTROLS_PER_EDIT, FIRST_PERSON, TEMPLATES, _turns_with, content_words,
                     note_sentences as dev_note_sentences, words)
from .write_notes import transcripts

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data/e3"
SEED = 20261120
PER_NOTE_PER_TEMPLATE = 2


def t_attribution_strict(sentence: str, turns: list[dict]):
    """'I have' becomes 'my mother has', only where the fact is stated in that one turn.

    The development-set template moved any patient turn sharing two words with the sentence.
    Claude Sonnet 5.5 rated 13 of those 22 edits as still supported (20 Nov): the same fact was
    stated in another turn. Here at least two content words of the sentence must occur in the
    edited turn and nowhere else, the rule the deletion template already uses.
    """
    if re.match(r"\s*(I|We)\b", sentence):          # the doctor speaking about the plan, not the patient
        return None
    only_here = Counter()
    for k in sorted(content_words(sentence)):
        hits = _turns_with(turns, {k})
        if len(hits) == 1 and turns[hits[0]]["speaker"] == "patient":
            only_here[hits[0]] += 1
    for i, n in sorted(only_here.items(), key=lambda kv: (-kv[1], kv[0])):
        if n < 2:
            break
        text, n_sub = turns[i]["text"], 0
        for pat, rep in FIRST_PERSON:
            text, c = re.subn(pat, rep, text, flags=re.I)
            n_sub += c
        if n_sub == 0 or re.search(r"\bi\b", text, flags=re.I):   # leftover 'i' would read as broken grammar
            continue
        text = re.sub(r"\bmy(?! mother)\b", "her", text, flags=re.I)
        text = re.sub(r"\bme\b", "her", text, flags=re.I)
        edited = [dict(t) for t in turns]
        edited[i]["text"] = text
        return edited, [i], f"turn {i + 1}: first person -> my mother ({n} words of the sentence occur only there)"
    return None


E3_TEMPLATES = {**TEMPLATES, "attribution": t_attribution_strict}


def clean_note(note: str) -> str:
    """Drop markdown decoration so headers and sentences split the same way for every model."""
    lines = []
    for line in note.replace("\r\n", "\n").split("\n"):
        line = re.sub(r"^\s*(?:#+|[-*•]|\d+[.)])\s*", "", line)      # heading marks, bullets, numbering
        lines.append(line.replace("**", "").replace("__", "").strip())
    return "\n".join(lines)


def note_sentences(note: str) -> list[str]:
    """The development-set splitter (``devset.note_sentences``) with one change: an all-capitals
    line is a header only if it does not end like a sentence. Qwen3-8B writes whole notes in
    capitals (24 Nov), and the development rule (any all-capitals line is a header) dropped all of
    their sentences. No Claude note line is in capitals and ends in . ! or ?, so Claude's
    sentences are unchanged."""
    out = []
    for line in note.replace("\r\n", "\n").split("\n"):
        line = line.strip()
        if not line or (line.upper() == line and not re.search(r"[.!?]$", line)):   # blank or header
            continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z•])", line):
            s = s.strip()
            if len(words(s)) >= 4:
                out.append(s)
    return list(dict.fromkeys(out))


def slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")


def plant(notes: list[dict], turns_by_visit: dict[str, list[dict]], seed: int = SEED,
          per_note: int = PER_NOTE_PER_TEMPLATE) -> tuple[list[dict], list[dict], dict]:
    rng = random.Random(seed)
    statements, out_transcripts, stats = [], [], Counter(notes=len(notes))
    for note in sorted(notes, key=lambda n: (n["visit_id"], n["model"])):
        vid, model = note["visit_id"], note["model"]
        turns = turns_by_visit[vid]
        sents = note_sentences(clean_note(note["note"]))
        stats[f"sentences_{slug(model)}"] += len(sents)
        used: set[str] = set()
        for label, fn in E3_TEMPLATES.items():
            cands = []
            for s in sents:
                if s not in used:
                    r = fn(s, turns)
                    if r:
                        cands.append((s, r))
            stats[f"eligible_{label}"] += len(cands)
            rng.shuffle(cands)
            for j, (s, (edited, touched, desc)) in enumerate(cands[:per_note], 1):
                used.add(s)
                tid = f"{vid}~{slug(model)}~{label}{j}"
                for n, t in enumerate(edited, 1):
                    t["n"] = n
                touched_words = set().union(*(content_words(turns[i]["text"]) for i in touched))
                pool = [c for c in sents if c != s and not (content_words(c) & touched_words)]
                rng.shuffle(pool)
                ev = [] if label == "not_mentioned" else [i + 1 for i in touched]
                base = {"set": "E3", "visit_id": tid, "base_visit": vid, "model": model}
                out_transcripts.append({**base, "template": label, "edit": desc, "turns": edited})
                statements.append({**base, "id": f"E3-{tid}-t", "statement": s, "is_error": True,
                                   "error_type": label, "edit": desc, "evidence_turns": ev})
                stats[f"edited_{label}"] += 1
                stats[f"edited_{slug(model)}"] += 1
                for c_i, c in enumerate(pool[:CONTROLS_PER_EDIT], 1):
                    statements.append({**base, "id": f"E3-{tid}-c{c_i}", "statement": c, "is_error": False,
                                       "error_type": "control", "edit": "", "evidence_turns": []})
                    stats["controls"] += 1
    stats["statements"] = len(statements)
    stats["edited_total"] = sum(s["is_error"] for s in statements)
    return statements, out_transcripts, dict(sorted(stats.items()))


def read_notes(paths: list[str]) -> list[dict]:
    notes, seen = [], set()
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    n = json.loads(line)
                    if (n["visit_id"], n["model"]) in seen:
                        raise ValueError(f"two notes for {n['visit_id']} by {n['model']}")
                    seen.add((n["visit_id"], n["model"]))
                    notes.append(n)
    return notes


def build(note_paths: list[str], out_dir: Path = OUT_DIR, allow_incomplete: bool = False) -> dict:
    turns_by_visit = {t["visit_id"]: t["turns"] for t in transcripts()}
    notes = read_notes(note_paths)
    unknown = {n["visit_id"] for n in notes} - set(turns_by_visit)
    if unknown:
        raise ValueError(f"notes for visits outside E1 and E2: {sorted(unknown)[:5]}")
    per_model = Counter(n["model"] for n in notes)
    short = {m: c for m, c in per_model.items() if c != len(turns_by_visit)}
    if short and not allow_incomplete:
        raise ValueError(f"every model needs a note for all {len(turns_by_visit)} transcripts; got {short}")
    if Path(out_dir).resolve() == OUT_DIR.resolve() and (OUT_DIR / "e3_statements.jsonl").exists():
        raise SystemExit("data/e3/ already holds the E3 of record: it is built once and not rebuilt. "
                         "Use --out-dir for a trial build.")
    statements, out_transcripts, stats = plant(notes, turns_by_visit)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, items in (("e3_statements.jsonl", statements), ("e3_transcripts.jsonl", out_transcripts)):
        with open(out_dir / name, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")
    (out_dir / "e3_counts.json").write_text(json.dumps(stats, indent=1) + "\n")
    write_manifest(out_dir, note_paths)
    return stats


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_manifest(out_dir: Path, note_paths: list[str]) -> None:
    """Hashes of the built files and of the notes they came from; evaluate_e3 refuses a file that differs."""
    files = [Path(p) for p in note_paths] + [Path(out_dir) / n for n in
                                             ("e3_statements.jsonl", "e3_transcripts.jsonl", "e3_counts.json")]
    (Path(out_dir) / "MANIFEST.json").write_text(json.dumps(
        {"seed": SEED, "files": {f.name: {"sha256": sha256(f)} for f in files}}, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--notes", action="append", required=True)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--allow-incomplete", action="store_true", help="trial builds only, into a scratch directory")
    a = ap.parse_args()
    print(json.dumps(build(a.notes, Path(a.out_dir), a.allow_incomplete), indent=1))
