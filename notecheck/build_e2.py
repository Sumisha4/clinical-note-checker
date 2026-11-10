"""Build E2: PriMock57 human evaluation (plan section 4, Table 2).

Source: babylonhealth/primock57, human_eval_data/results.csv (Moramarco et al., ACL 2022):
228 notes from 10 models, each post-edited by 5 clinicians.

The answer-key rules implemented here are the frozen ones in docs/answer_keys.md.
Run:  python -m notecheck.build_e2
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from html.parser import HTMLParser
from pathlib import Path

from .transcripts import primock_turns

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/primock57"
RESULTS = RAW / "human_eval_data/results.csv"
OUT_DIR = ROOT / "data/eval"

EVALUATORS = tuple(f"evaluator_{i}" for i in range(1, 6))
MAJORITY = 3  # rule E2-3: at least three of the five clinicians


def visit_id(consultation: str) -> str:
    """results.csv writes day1_consultation010 for the transcript day1_consultation10."""
    return re.sub(r"consultation0(\d+)$", lambda m: "consultation%02d" % int(m.group(1)), consultation)


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _contains(long: list[str], short: list[str]) -> bool:
    n = len(short)
    return n > 0 and any(long[i:i + n] == short for i in range(len(long) - n + 1))


def tokens_match(a: list[str], b: list[str]) -> bool:
    """Rule E2-2: one token sequence occurs as a contiguous run inside the other."""
    return _contains(a, b) if len(a) >= len(b) else _contains(b, a)


class _PostEdit(HTMLParser):
    """Recover the original note text from a post-edited note.

    Text inside <insert> was added by the clinician and is skipped; text inside
    <delete> was in the original note and is flagged as deleted.
    """

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.chars: list[tuple[str, bool]] = []
        self.ins = 0
        self.dele = 0

    def handle_starttag(self, tag, attrs):
        if tag == "insert":
            self.ins += 1
        elif tag == "delete":
            self.dele += 1
        elif tag in ("br", "p", "div"):
            self.chars.append(("\n", False))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if tag == "insert":
            self.ins = max(0, self.ins - 1)
        elif tag == "delete":
            self.dele = max(0, self.dele - 1)

    def handle_data(self, data):
        if self.ins:
            return
        for ch in data:
            self.chars.append((" " if ch == "\xa0" else ch, self.dele > 0))


def original_with_deletions(post_edited: str) -> list[tuple[str, bool]]:
    p = _PostEdit()
    p.feed(post_edited or "")
    p.close()
    return p.chars


def note_lines(note: str) -> list[str]:
    """Rule E2-1: a statement is one non-empty line of the model note."""
    return [ln.strip() for ln in note.replace("\r\n", "\n").split("\n") if ln.strip()]


def deleted_segments(note: str, post_edited: str) -> tuple[dict[int, list[str]], bool]:
    """Map each statement index to the text runs the clinician deleted inside it.

    Returns (segments by statement index, whether the recovered original matched the
    model note exactly once whitespace is ignored).
    """
    lines = note_lines(note)
    note_chars: list[tuple[str, int]] = []         # non-whitespace chars with line index
    for li, ln in enumerate(lines):
        note_chars += [(ch, li) for ch in ln if not ch.isspace()]
    orig = original_with_deletions(post_edited)
    orig_ns = [(i, ch) for i, (ch, _) in enumerate(orig) if not ch.isspace()]

    a = "".join(ch for _, ch in orig_ns)
    b = "".join(ch for ch, _ in note_chars)
    exact = a == b
    line_of: dict[int, int] = {}                   # index into `orig` -> statement index
    if exact:
        for (oi, _), (_, li) in zip(orig_ns, note_chars):
            line_of[oi] = li
    else:
        for blk in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
            for k in range(blk.size):
                line_of[orig_ns[blk.a + k][0]] = note_chars[blk.b + k][1]

    segs: dict[int, list[str]] = defaultdict(list)
    cur, cur_line = [], None

    def flush():
        nonlocal cur, cur_line
        if cur and cur_line is not None:
            segs[cur_line].append("".join(cur).strip())
        cur, cur_line = [], None

    for i, (ch, deleted) in enumerate(orig):
        if ch.isspace():
            if cur and deleted:
                cur.append(" ")
            elif cur and ch == "\n":
                flush()
            continue
        li = line_of.get(i)
        if not deleted or li is None:
            flush()
            continue
        if cur_line is not None and li != cur_line:
            flush()
        cur.append(ch)
        cur_line = li
    flush()
    return segs, exact


def parse_statement_list(cell: str) -> list[dict]:
    """The clinician's own list: `!` opens a critical item, `-` a non-critical one.

    A line with neither prefix continues the previous item (rule E2-4).
    """
    items: list[dict] = []
    for ln in (cell or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        ln = ln.strip()
        if not ln:
            continue
        if ln[0] in "!-":
            items.append({"critical": ln[0] == "!", "text": ln[1:].strip()})
        elif items:
            items[-1]["text"] += " " + ln
        else:
            items.append({"critical": False, "text": ln, "no_prefix": True})
    return items


def build() -> dict:
    csv.field_size_limit(10**9)
    with open(RESULTS, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["Model"] != "doctor"]

    stats = Counter(rows_model=len(rows))
    notes: dict[tuple[str, str], dict] = {}
    for r in rows:
        key = (visit_id(r["Consultation"]), r["Model"])
        n = notes.setdefault(key, {"note": r["Model Note"], "rows": {}})
        if n["note"] != r["Model Note"]:
            raise ValueError(f"note text differs between evaluators for {key}")
        if r["Evaluator"] in n["rows"]:
            raise ValueError(f"duplicate evaluator row for {key}")
        n["rows"][r["Evaluator"]] = r

    statements = []
    for (visit, model) in sorted(notes):
        n = notes[(visit, model)]
        if set(n["rows"]) != set(EVALUATORS):
            raise ValueError(f"{visit} {model}: expected 5 evaluators, got {sorted(n['rows'])}")
        lines = note_lines(n["note"])
        marks = [dict() for _ in lines]
        for ev in EVALUATORS:
            r = n["rows"][ev]
            listed = parse_statement_list(r["Incorrect statements"])
            for it in listed:
                it["tokens"] = tokens(it["text"])
            segs, exact = deleted_segments(n["note"], r["Post-edited note"])
            stats["alignment_exact" if exact else "alignment_fuzzy"] += 1
            matched_items = set()
            for li in range(len(lines)):
                incorrect = critical = False
                deleted_any = False
                for seg in segs.get(li, []):
                    st = tokens(seg)
                    if not st:
                        continue
                    deleted_any = True
                    for k, it in enumerate(listed):
                        if it["tokens"] and tokens_match(st, it["tokens"]):
                            incorrect = True
                            critical = critical or it["critical"]
                            matched_items.add(k)
                marks[li][ev] = {"incorrect": incorrect, "critical": critical}
                stats["marks_deleted"] += deleted_any
                stats["marks_incorrect"] += incorrect
                stats["marks_deleted_but_not_listed"] += deleted_any and not incorrect
            stats["listed_items"] += len(listed)
            stats["listed_items_matched"] += len(matched_items)
            stats["listed_items_no_prefix"] += sum(1 for it in listed if it.get("no_prefix"))
        for li, ln in enumerate(lines):
            n_inc = sum(marks[li][ev]["incorrect"] for ev in EVALUATORS)
            n_crit = sum(marks[li][ev]["critical"] for ev in EVALUATORS)
            statements.append({
                "id": f"E2-{visit}-{model}-{li + 1:02d}",
                "set": "E2",
                "visit_id": visit,
                "note_id": f"{visit}-{model}",
                "model": model,
                "statement": ln,
                "marks": marks[li],
                "n_incorrect": n_inc,
                "n_critical": n_crit,
                "is_error": n_inc >= MAJORITY,      # rule E2-3
                "is_target": n_crit >= MAJORITY,    # rule E2-5
            })

    transcripts = []
    for visit in sorted({v for v, _ in notes}):
        transcripts.append({
            "visit_id": visit, "set": "E2", "source": "primock57",
            "turns": primock_turns(RAW / f"transcripts/{visit}_doctor.TextGrid",
                                   RAW / f"transcripts/{visit}_patient.TextGrid"),
        })

    stats["visits"] = len(transcripts)
    stats["notes"] = len(notes)
    stats["statements"] = len(statements)
    stats["statements_error"] = sum(s["is_error"] for s in statements)
    stats["statements_target_critical"] = sum(s["is_target"] for s in statements)
    stats["statements_any_mark"] = sum(s["n_incorrect"] > 0 for s in statements)
    stats["visits_with_target"] = len({s["visit_id"] for s in statements if s["is_target"]})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_jsonl(OUT_DIR / "e2_statements.jsonl", statements)
    _write_jsonl(OUT_DIR / "e2_transcripts.jsonl", transcripts)
    return dict(sorted(stats.items()))


def _write_jsonl(path: Path, items: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
