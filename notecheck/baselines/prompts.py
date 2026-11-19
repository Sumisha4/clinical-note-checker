"""Prompts for the prompted baselines (Qwen3-8B and Claude Sonnet 5.5).

Every baseline may use up to five prompts selected on development data (plan
section 2). Add candidates here under a new key; the one used for the test run is
named on the command line and recorded in every output line.
"""
from __future__ import annotations

import re

SYSTEM = (
    "You check clinical notes against the recorded visit. You are given the transcript of a "
    "doctor-patient visit with numbered turns, and one statement taken from the clinical note "
    "written for that visit. Judge only whether the transcript supports the statement; do not "
    "judge whether it is good medicine."
)

PROMPTS = {
    "v1": (
        "Statement from the note:\n{statement}\n\n"
        "How likely is it that this statement is NOT supported by the transcript? Typical problems "
        "are a finding that was never mentioned, a reversed yes or no, a wrong drug, dose or number, "
        "and a relative's condition recorded as the patient's.\n"
        "Answer with a single whole number from 0 (certainly supported) to 100 (certainly not "
        "supported) on the last line, in the form: RATING: <number>\n"
        "Reply with that line only, no explanation."
    ),
    # v2: find the evidence first, then rate
    "v2": (
        "Statement from the note:\n{statement}\n\n"
        "Step 1. Write the number of the one turn that best supports this statement, or NONE if no turn "
        "does, in the form: TURN: <number or NONE>\n"
        "Step 2. Check that turn against the statement: who it is about, yes versus no, and every drug, "
        "dose and number.\n"
        "Step 3. On the last line give a single whole number from 0 (certainly supported) to 100 "
        "(certainly not supported), in the form: RATING: <number>\n"
        "Reply with the TURN line and the RATING line only, no explanation."
    ),
}


def transcript_block(transcript: str) -> str:
    return f"Transcript of the visit:\n{transcript}"


def statement_block(statement: str, prompt: str = "v1") -> str:
    return PROMPTS[prompt].format(statement=statement)


_THINK = re.compile(r"<think>.*?</think>", re.S)
_RATING = re.compile(r"RATING\b[^0-9\n]{0,12}(\d{1,3})(?!\d)", re.I)
_LAST_NUMBER = re.compile(r"(?<![\d.])(\d{1,3})(?![\d.])")


def parse_rating(text: str) -> int | None:
    """The 0-100 rating, or None if the reply has no usable one.

    Accepts the asked form with decoration ("**RATING:** 20", "RATING: <20>"). Failing that,
    the last number on the last non-empty line, which is where the rating was asked for.
    """
    text = _THINK.sub("", text or "")
    if "<think>" in text:                      # reasoning that never closed: no answer was given
        return None
    hits = _RATING.findall(text)
    if hits:
        value = int(hits[-1])
    else:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        nums = _LAST_NUMBER.findall(lines[-1]) if lines else []
        if not nums or re.search(r"\bTURN\b", lines[-1], re.I):
            return None
        value = int(nums[-1])
    return value if 0 <= value <= 100 else None
