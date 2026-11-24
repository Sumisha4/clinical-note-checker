import json

from notecheck import counterfactual as cf

DIALOGUE = "\n".join([
    "[doctor] hi , how are you doing today ?",
    "[patient] i've had a cough for about three weeks and some wheezing at night .",
    "[doctor] any fever or chills ?",
    "[patient] no fever , no chills .",
    "[doctor] i'm going to start albuterol , two puffs every six hours as needed .",
    "[patient] okay , sounds good .",
])
NOTE = "\n".join([
    "HISTORY OF PRESENT ILLNESS",
    "The patient reports a cough for three weeks with wheezing at night.",
    "He denies fever and chills.",
    "PLAN",
    "Start albuterol 2 puffs every 6 hours as needed.",
])
from notecheck.transcripts import aci_turns

VISIT = {"id": "D2N900", "source": "aci", "turns": aci_turns(DIALOGUE), "note": NOTE}


def task(type_, statement, unique):
    return {"type": type_, "statement": statement, "unique": unique}


def test_checks_accept_what_each_type_asks_and_reject_the_rest():
    old = "i've had a cough for about three weeks and some wheezing at night ."
    s = "The patient reports a cough for three weeks with wheezing at night."
    u = ["cough", "wheezing"]
    assert cf.check(task("wrong_value", s, u), old, old.replace("three", "five")) is None
    assert cf.check(task("wrong_value", s, u), old, old.replace("night", "day")) == "value not changed"
    assert cf.check(task("negation", s, u), old, "i have n't had a cough or any wheezing at night .") is None
    assert cf.check(task("attribution", s, u), old, "my husband has had a cough for about three weeks and some wheezing at night .") is None
    assert cf.check(task("attribution", s, u), old, "i've had a cough for three weeks and wheezing .") is not None
    assert cf.check(task("not_mentioned", s, u), old, "i've been feeling okay otherwise .") is None
    assert cf.check(task("not_mentioned", s, u), old, "i've had a cough lately .") == "fact still mentioned"
    assert cf.check(task("neutral", s, u), old, "for about three weeks i've had a cough , plus some wheezing at night .") is None
    assert cf.check(task("neutral", s, u), old, "for about two weeks i've had a cough and wheezing at night .") == "numbers changed"
    assert cf.check(task("neutral", s, u), old, "i've not had a cough for three weeks , just wheezing at night .") == "negation changed"
    assert cf.check(task("neutral", s, u), old, old) == "unchanged or empty"


def test_negation_counter_ignores_words_ending_in_nt():
    assert cf._neg("the patient wants to start treatment") == cf._neg("the patient will start")
    assert cf._neg("i do n't") != cf._neg("i do")


def test_evidence_turn_needs_two_words_found_only_there():
    turns = [{"n": 1, "speaker": "patient", "text": "my cough and wheezing are bad"},
             {"n": 2, "speaker": "doctor", "text": "the cough sounds bad"}]
    assert cf.evidence_turn("Cough and wheezing at night.", turns) is None        # only 'wheezing' is unique
    turns[0]["text"] += " at night lately"
    assert cf.evidence_turn("Wheezing at night lately.", turns)[0] == 0


class Fake:
    """Breaks the first attempt of every task, then answers by a fixed rule."""

    def __init__(self):
        self.calls = 0

    def rewrite(self, prompts, attempt):
        self.calls += 1
        out = []
        for m in prompts:
            target = m[1]["content"].rsplit(":\n", 1)[1]
            kind = next(k for k, v in cf.INSTRUCTION.items() if v in m[1]["content"])
            if attempt == 0:
                out.append(target)                                   # unchanged: rejected
            elif kind == "neutral":
                out.append("so , " + target)
            elif kind == "not_mentioned":
                out.append("okay .")
            elif kind == "wrong_value":
                out.append(target.replace("three", "nine").replace("two", "eight").replace("six", "ten"))
            elif kind == "attribution":
                out.append("my mother says " + target.replace("i've", "she has"))
            else:
                out.append("no , " + target.replace("had", "not had"))
        return out


def test_generate_retries_caches_and_assembles_in_the_pilot_format(tmp_path):
    cache = tmp_path / "cache.jsonl"
    fake = Fake()
    accepted, stats, turns_of = cf.generate([VISIT], fake, cache, per_type=2)
    assert accepted and all(a["attempt"] == 1 for a in accepted)
    assert stats["tried_neutral"] == sum(stats[f"tried_{t}"] for t in cf.ERROR_TYPES)

    st, tr, counts = cf.assemble(accepted, turns_of, {"D2N900": NOTE}, stats)
    by_visit = {t["visit_id"]: t for t in tr}
    for s in st:                                       # the fields notecheck.checker.data.load reads
        assert {"id", "visit_id", "base_visit", "error_type", "statement", "is_error"} <= set(s)
        assert s["visit_id"] in by_visit and s["base_visit"] == "D2N900"
    targets = [s for s in st if s["id"].endswith("-t")]
    assert {s["is_error"] for s in targets if s["error_type"] == "neutral"} == {False}
    assert all(s["is_error"] for s in targets if s["error_type"] in cf.ERROR_TYPES)
    for t in tr:                                       # exactly one turn differs from the original
        orig = turns_of["D2N900"]
        assert sum(a["text"] != b["text"] for a, b in zip(orig, t["turns"])) == 1

    # a second run is served from the cache and gives the same data
    again = Fake()
    accepted2, _, _ = cf.generate([VISIT], again, cache, per_type=2)
    assert again.calls == 0
    assert json.dumps(accepted2, sort_keys=True) == json.dumps(accepted, sort_keys=True)


def test_clean_strips_labels_and_quotes():
    assert cf.clean('patient: "no fever ."', "patient") == "no fever ."
    assert cf.clean("[4] patient: no fever .\n\nThis keeps the facts.", "patient") == "no fever ."
