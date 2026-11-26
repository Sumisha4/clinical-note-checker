"""Shared plumbing for every compared system (plan section 2).

Each system gets the same input: one note statement and the full transcript with
numbered, speaker-labelled turns. It returns a score, higher = more likely wrong.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Protocol

from ..transcripts import render

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "data/eval"
TEST_SETS = ("e1", "e2", "e3")
E3 = ROOT / "data/e3"


class Scorer(Protocol):
    name: str

    def score(self, statements: list[str], transcript: str) -> list[dict]:
        """One dict per statement with at least {"score": float}; same transcript for all."""


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_items(statements_path: str | Path, transcripts_path: str | Path) -> list[dict]:
    """Statements grouped by visit: [{"visit_id", "transcript", "statements": [{"id", "statement"}]}]."""
    transcripts = {t["visit_id"]: render(t["turns"]) for t in read_jsonl(transcripts_path)}
    visits: dict[str, dict] = {}
    for s in read_jsonl(statements_path):
        v = visits.setdefault(s["visit_id"], {"visit_id": s["visit_id"],
                                              "transcript": transcripts[s["visit_id"]], "statements": []})
        v["statements"].append({"id": s["id"], "statement": s["statement"]})   # labels never leave the file
    return list(visits.values())


def test_set_paths(name: str) -> tuple[Path, Path]:
    d = E3 if name == "e3" else EVAL
    return d / f"{name}_statements.jsonl", d / f"{name}_transcripts.jsonl"


def run(scorer: Scorer, visits: Iterable[dict], out_path: str | Path, batch: int = 16) -> int:
    """Score every statement and append to ``out_path``; statements already there are skipped."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    written = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for v in visits:
            todo = [s for s in v["statements"] if s["id"] not in done]
            for i in range(0, len(todo), batch):
                chunk = todo[i:i + batch]
                results = scorer.score([s["statement"] for s in chunk], v["transcript"])
                if len(results) != len(chunk):
                    raise RuntimeError(f"{scorer.name}: {len(results)} results for {len(chunk)} statements")
                for s, r in zip(chunk, results):
                    f.write(json.dumps({"id": s["id"], "system": scorer.name, **r}) + "\n")
                    written += 1
                f.flush()
    return written
