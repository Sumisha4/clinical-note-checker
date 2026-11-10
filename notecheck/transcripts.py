"""Transcripts as numbered, speaker-labelled turns (plan section 1).

Every transcript, whatever its source, becomes a list of
``{"n": 1-based turn number, "speaker": str, "text": str}``.
"""
from __future__ import annotations

import re
from pathlib import Path

_ACI_TURN = re.compile(r"^\[([^\]]+)\]\s*(.*)$")


def aci_turns(dialogue: str) -> list[dict]:
    """ACI-Bench dialogue: one ``[speaker] text`` turn per line.

    A line without a speaker tag continues the previous turn.
    """
    turns: list[dict] = []
    for line in dialogue.replace("\r\n", "\n").split("\n"):
        line = line.strip()
        if not line:
            continue
        m = _ACI_TURN.match(line)
        if m:
            turns.append({"speaker": m.group(1).strip().lower(), "text": m.group(2).strip()})
        elif turns:
            turns[-1]["text"] = (turns[-1]["text"] + " " + line).strip()
        else:
            turns.append({"speaker": "unknown", "text": line})
    for i, t in enumerate(turns, 1):
        t["n"] = i
    return [{"n": t["n"], "speaker": t["speaker"], "text": t["text"]} for t in turns]


_TG_INTERVAL = re.compile(
    r'intervals \[\d+\]:\s*xmin = ([0-9.eE+-]+)\s*xmax = ([0-9.eE+-]+)\s*text = "((?:[^"]|"")*)"',
    re.S,
)
_PRIMOCK_TAGS = ("<UNSURE>", "</UNSURE>", "<UNIN/>", "<INAUDIBLE_SPEECH/>")


def _strip_primock_tags(text: str) -> str:
    for t in _PRIMOCK_TAGS:
        text = text.replace(t, "")
    return re.sub(r"\s+", " ", text).strip()


def textgrid_utterances(path: str | Path) -> list[dict]:
    """Non-empty intervals of a single-tier Praat TextGrid (PriMock57 format)."""
    raw = Path(path).read_text(encoding="utf-8")
    out = []
    for m in _TG_INTERVAL.finditer(raw):
        text = _strip_primock_tags(m.group(3).replace('""', '"'))
        if text:
            out.append({"from": float(m.group(1)), "to": float(m.group(2)), "text": text})
    return out


def primock_turns(doctor_tg: str | Path, patient_tg: str | Path) -> list[dict]:
    """Merge the doctor and patient channels by start time, as PriMock57's own script does."""
    utts = [dict(u, speaker="doctor") for u in textgrid_utterances(doctor_tg)]
    utts += [dict(u, speaker="patient") for u in textgrid_utterances(patient_tg)]
    utts.sort(key=lambda u: u["from"])  # stable: doctor first on an exact tie
    return [{"n": i, "speaker": u["speaker"], "text": u["text"]} for i, u in enumerate(utts, 1)]


def render(turns: list[dict]) -> str:
    """The transcript exactly as every compared system receives it."""
    return "\n".join(f"[{t['n']}] {t['speaker']}: {t['text']}" for t in turns)
