"""Template development set: planted errors on the 20 ACI-Bench development visits.

NOTE: data/dev/ as committed on 18 Nov is the development set of record. It was built before
the deletion template was made order-independent, so rebuilding it can change a few items.
Do not rebuild it; results are scored against the committed files.

Follows the E3 design of the plan (section 4) with fixed templates only, no language
model: the note sentence is left as written and one transcript turn is edited so that
the sentence stops being supported. Sentences of the same note that share no content
word with the edited turn are the controls.

A sentence is edited only if its key term or number occurs in exactly one turn.
Labels are known by construction, so this set may be used for development; E1 and E2
may not.

    python -m notecheck.devset
"""
from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

from .transcripts import aci_turns

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/aci-bench/data/challenge_data/valid.csv"
OUT_DIR = ROOT / "data/dev"
SEED = 20261118
PER_VISIT_PER_TEMPLATE = 3
CONTROLS_PER_EDIT = 2

STOP = set("""the and for with that this from have has had was were are his her she him they their them patient
patients reports reported report denies denied states stated notes noted today also been will would should could
about after before which while there here then than into over under some any not does did doing being very more
most other such only both each few when where what who whom how why your yours our ours you she's he's doctor
history present presents presenting presented exam examination review medical past plan assessment treatment
continue continued follow followup instructed advised discussed recommend recommended understands agrees
well currently since last time times week weeks month months year years day days ago left right""".split())

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty", 60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety"}


def number_word(n: int) -> str | None:
    if 0 <= n < 20:
        return ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return TENS[t * 10] + ("" if o == 0 else "-" + ONES[o])
    return None


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def content_words(text: str) -> set[str]:
    return {w for w in words(text) if len(w) >= 4 and w not in STOP and not w.isdigit()}


def note_sentences(note: str) -> list[str]:
    out = []
    for line in note.replace("\r\n", "\n").split("\n"):
        line = line.strip()
        if not line or line.upper() == line:          # blank or a section header
            continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z•])", line):
            s = s.strip()
            if len(words(s)) >= 4:
                out.append(s)
    return list(dict.fromkeys(out))


def _turns_with(turns: list[dict], forms: set[str]) -> list[int]:
    return [i for i, t in enumerate(turns) if forms & set(words(t["text"]))]


def _replace_word(text: str, old: str, new: str) -> str:
    return re.sub(rf"(?<![a-z0-9-]){re.escape(old)}(?![a-z0-9-])", new, text, count=1, flags=re.I)


# ---- templates: each returns (edited turns, indices of touched turns, description) or None ----

def t_value(sentence: str, turns: list[dict]):
    """Change a number in the one turn that states it."""
    shared_needed = content_words(sentence)
    for num in re.findall(r"(?<![\d./-])\d{1,3}(?![\d./%-])", sentence):
        n = int(num)
        forms = {num} | ({number_word(n)} if number_word(n) else set())
        hits = _turns_with(turns, forms)
        if len(hits) != 1 or not (shared_needed & content_words(turns[hits[0]]["text"])):
            continue
        i = hits[0]
        old = next(f for f in forms if f in words(turns[i]["text"]))
        present = set(words(turns[i]["text"]))
        new = None
        for new_n in ((n * 2, n * 3) if 0 < n <= 12 else (n + 10, n + 30, n * 2)):
            cand = str(new_n) if old.isdigit() else (number_word(new_n) or str(new_n))
            if cand not in present and str(new_n) not in present:
                new = cand
                break
        if new is None:
            continue
        edited = [dict(t) for t in turns]
        edited[i]["text"] = _replace_word(turns[i]["text"], old, new)
        return edited, [i], f"turn {i + 1}: {old} -> {new}"
    return None


YES = {"yes", "yeah", "yep", "yup"}
NO = {"no", "nope"}


def t_negation(sentence: str, turns: list[dict]):
    """Reverse a short yes/no answer to the question the sentence rests on."""
    cw = content_words(sentence)
    best = None
    for i, t in enumerate(turns[:-1]):
        if t["speaker"] != "doctor" or "?" not in t["text"]:
            continue
        ans = [w for w in words(turns[i + 1]["text"]) if w not in ("uh", "um")]
        if not ans or len(ans) > 6 or ans[0] not in YES | NO:
            continue
        shared = cw & content_words(t["text"])
        unique = {k for k in shared if len(_turns_with(turns, {k})) == 1}
        if len(shared) >= 2 or unique:
            score = (len(unique), len(shared))
            if best is None or score > best[0]:
                best = (score, i, ans[0])
    if best is None:
        return None
    _, i, first = best
    edited = [dict(t) for t in turns]
    edited[i + 1]["text"] = "yes ." if first in NO else "no ."
    return edited, [i, i + 1], f"turn {i + 2}: answer reversed ({first})"


FIRST_PERSON = [
    (r"\bi 've\b|\bi've\b|\bi have\b", "my mother has"), (r"\bi 'm\b|\bi'm\b|\bi am\b", "my mother is"),
    (r"\bi was\b", "my mother was"), (r"\bi had\b", "my mother had"), (r"\bi did\b", "my mother did"),
    (r"\bi do n't\b|\bi don't\b", "my mother does n't"), (r"\bi feel\b", "my mother feels"),
    (r"\bi take\b", "my mother takes"), (r"\bi get\b", "my mother gets"), (r"\bi started\b", "my mother started"),
    (r"\bi noticed\b", "my mother noticed"), (r"\bi went\b", "my mother went"), (r"\bi got\b", "my mother got"),
]


def t_attribution(sentence: str, turns: list[dict]):
    """Move the patient's own statement to a relative: 'I have' becomes 'my mother has'."""
    if re.match(r"\s*(I|We)\b", sentence):          # the doctor speaking about the plan, not the patient
        return None
    cw = content_words(sentence)
    ranked = sorted(((len(cw & content_words(t["text"])), -i) for i, t in enumerate(turns)
                     if t["speaker"] == "patient"), reverse=True)
    for shared, neg_i in ranked:
        if shared < 2:
            break
        i = -neg_i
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
        return edited, [i], f"turn {i + 1}: first person -> my mother"
    return None


def t_omission(sentence: str, turns: list[dict]):
    """Delete the one turn that carries the sentence: at least two of its words occur nowhere else."""
    per_turn = Counter()
    for k in sorted(content_words(sentence)):      # sorted: set order varies between Python processes
        hits = _turns_with(turns, {k})
        if len(hits) == 1:
            per_turn[hits[0]] += 1
    if not per_turn:
        return None
    i, n = min(per_turn.items(), key=lambda kv: (-kv[1], kv[0]))
    if n < 2:
        return None
    edited = [dict(t) for j, t in enumerate(turns) if j != i]
    return edited, [i], f"turn {i + 1} deleted ({n} words of the sentence occur only there)"


TEMPLATES = {"wrong_value": t_value, "negation": t_negation, "attribution": t_attribution, "not_mentioned": t_omission}


def training_pool_rows() -> list[dict]:
    """The 133 ACI-Bench visits that are neither E1 test visits nor development visits."""
    pool = set(json.loads((ROOT / "data/eval/aci_splits.json").read_text())["training_pool_visits"])
    rows = []
    for path in sorted(SOURCE.parent.glob("*.csv")):
        if not path.stem.endswith("_metadata"):
            with open(path, newline="", encoding="utf-8") as f:
                rows += [r for r in csv.DictReader(f) if r["encounter_id"] in pool]
    if len(rows) != len(pool):
        raise ValueError(f"expected {len(pool)} training visits, found {len(rows)}")
    return rows


def build(seed: int = SEED, visits: list[dict] | None = None, out_dir: Path = OUT_DIR, tag: str = "dev",
          per_visit: int = PER_VISIT_PER_TEMPLATE) -> dict:
    csv.field_size_limit(10**9)
    if visits is None:
        with open(SOURCE, newline="", encoding="utf-8") as f:
            visits = list(csv.DictReader(f))
    PER_VISIT_PER_TEMPLATE_ = per_visit
    OUT_DIR_ = out_dir
    TAG = tag.upper()
    rng = random.Random(seed)
    statements, transcripts, stats = [], [], Counter(visits=len(visits))
    for v in sorted(visits, key=lambda r: r["encounter_id"]):
        vid = v["encounter_id"]
        turns = aci_turns(v["dialogue"])
        sents = note_sentences(v["note"])
        used: set[str] = set()
        for label, fn in TEMPLATES.items():
            cands = []
            for s in sents:
                if s in used:
                    continue
                r = fn(s, turns)
                if r:
                    cands.append((s, r))
            stats[f"eligible_{label}"] += len(cands)
            rng.shuffle(cands)
            for j, (s, (edited, touched, desc)) in enumerate(cands[:PER_VISIT_PER_TEMPLATE_], 1):
                used.add(s)
                tid = f"{vid}~{label}{j}"
                for n, t in enumerate(edited, 1):
                    t["n"] = n
                touched_words = set().union(*(content_words(turns[i]["text"]) for i in touched))
                pool = [c for c in sents if c != s and not (content_words(c) & touched_words)]
                rng.shuffle(pool)
                # evidence = the edited turn in the edited transcript (none when the turn was deleted)
                ev = [] if label == "not_mentioned" else [i + 1 for i in touched]
                transcripts.append({"visit_id": tid, "set": TAG, "base_visit": vid, "template": label,
                                    "edit": desc, "turns": edited})
                statements.append({"id": f"{TAG}-{tid}-t", "set": TAG, "visit_id": tid, "base_visit": vid,
                                   "statement": s, "is_error": True, "error_type": label, "edit": desc,
                                   "evidence_turns": ev})
                stats[f"edited_{label}"] += 1
                for c_i, c in enumerate(pool[:CONTROLS_PER_EDIT], 1):
                    statements.append({"id": f"{TAG}-{tid}-c{c_i}", "set": TAG, "visit_id": tid, "base_visit": vid,
                                       "statement": c, "is_error": False, "error_type": "control", "edit": "",
                                       "evidence_turns": []})
                    stats["controls"] += 1
    stats["statements"] = len(statements)
    stats["edited_total"] = sum(s["is_error"] for s in statements)
    OUT_DIR_.mkdir(parents=True, exist_ok=True)
    for name, items in ((f"{tag}_statements.jsonl", statements), (f"{tag}_transcripts.jsonl", transcripts)):
        with open(OUT_DIR_ / name, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")
    (OUT_DIR_ / f"{tag}_counts.json").write_text(json.dumps(dict(sorted(stats.items())), indent=1) + "\n")
    return dict(sorted(stats.items()))


def build_pilot_train(per_visit: int = 4) -> dict:
    """Pilot training data: the same fixed templates on the 133 training visits (no language model yet)."""
    return build(seed=SEED + 1, visits=training_pool_rows(), out_dir=ROOT / "data/train", tag="pilot",
                 per_visit=per_visit)


if __name__ == "__main__":
    import sys
    print(json.dumps(build_pilot_train() if "--train" in sys.argv else build(), indent=1))
