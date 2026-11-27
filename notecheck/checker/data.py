"""Training examples for the fine-tuned checker (plan section 3).

Each example is one note statement plus its full transcript, rendered exactly as every
compared system receives it (``transcripts.render``), with the same system prompt as the
prompted baselines. The model answers a single word: "Yes" if the transcript supports the
statement, "No" if it does not. At scoring time the score is the probability of "No"
(higher means more likely wrong), read from one forward pass, so it is continuous rather
than a coarse 0-100 rating.

Only visits of the 133-visit training pool may be used (CLAUDE.md rule 6). ``load`` checks
every example's base visit against ``data/eval/aci_splits.json`` and refuses anything else.

This module needs no torch, so its logic is tested on any machine.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from ..baselines.common import read_jsonl
from ..baselines.prompts import SYSTEM, transcript_block
from ..transcripts import render

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "data/eval/aci_splits.json"

QUESTION = (
    "Statement from the note:\n{statement}\n\n"
    "Is this statement supported by the transcript? Check who it is about, yes versus no, and "
    "every drug, dose and number. Answer with one word: Yes or No."
)
SUPPORTED, UNSUPPORTED = "Yes", "No"


def messages(transcript: str, statement: str) -> list[dict]:
    """Chat messages for one statement; the transcript is already rendered."""
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": transcript_block(transcript) + "\n\n" + QUESTION.format(statement=statement)},
    ]


def training_pool() -> set[str]:
    return set(json.loads(SPLITS.read_text())["training_pool_visits"])


# Outside sources and the visit-id prefix each one uses: MTS-Dialog and MedSynth from the
# generator (notecheck/train_sources.py, which drops any visit sharing too much text with an E1,
# E2 or development transcript), and ANLI (notecheck/checker/anli.py, general-domain NLI, not
# clinical). None of them is a test or development set.
OUTSIDE_SOURCES = {"mts": "MTS-", "medsynth": "MEDSYNTH-", "anli": "ANLI-"}


def allowed(base: str, source: str | None, pool: set[str]) -> bool:
    """ACI rows (or rows with no source) must come from the training pool; MTS-Dialog and MedSynth
    rows must carry their own id prefix, so an ACI visit cannot pass as one of them."""
    if source in OUTSIDE_SOURCES:
        return base.startswith(OUTSIDE_SOURCES[source])
    return base in pool


def load(statements_path: str | Path, transcripts_path: str | Path) -> list[dict]:
    """Labelled examples: {"id", "base_visit", "error_type", "transcript", "statement", "answer"}.

    Raises if any ACI example comes from a visit outside the training pool, or if an MTS-Dialog or
    MedSynth example does not carry that source's visit id.
    """
    pool = training_pool()
    transcripts = {}
    for t in read_jsonl(transcripts_path):
        transcripts[t["visit_id"]] = (t["base_visit"], t.get("source"), render(t["turns"]))
    out = []
    for s in read_jsonl(statements_path):
        base, source, text = transcripts[s["visit_id"]]
        source = s.get("source", source)
        if not allowed(base, source, pool) or not allowed(s.get("base_visit", base), source, pool):
            raise ValueError(f"{s['id']}: visit {base} ({source or 'aci'}) is not in the training pool; "
                             "training on test or development visits is not allowed")
        out.append({"id": s["id"], "base_visit": base, "error_type": s["error_type"], "transcript": text,
                    "statement": s["statement"], "answer": UNSUPPORTED if s["is_error"] else SUPPORTED})
    return out


def split_by_visit(examples: list[dict], val_fraction: float = 0.1, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Hold out whole base visits, so no transcript appears on both sides."""
    visits = sorted({e["base_visit"] for e in examples})
    rng = random.Random(seed)
    rng.shuffle(visits)
    n_val = max(1, round(len(visits) * val_fraction)) if val_fraction > 0 else 0
    held = set(visits[:n_val])
    return [e for e in examples if e["base_visit"] not in held], [e for e in examples if e["base_visit"] in held]
