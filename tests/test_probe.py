"""Shortcut probe: building the three paired conditions, and scoring them."""
import re

import numpy as np
import pytest

from notecheck import probe, probe_eval


def _visit(vid, fact_turn, note):
    turns = [{"n": 1, "speaker": "doctor", "text": "hello , how are you doing today ?"},
             {"n": 2, "speaker": "patient", "text": fact_turn},
             {"n": 3, "speaker": "doctor", "text": "okay , let us talk about the plan ."}]
    return {"id": vid, "turns": turns, "note": note}


VISITS = [
    _visit("V1", "i have had sharp knee swelling after jogging for two weeks .",
           "HPI\nThe patient reports sharp knee swelling after jogging.\nThe patient agrees with the plan."),
    _visit("V2", "my migraine headaches started after the accident last spring .",
           "HPI\nShe reports migraine headaches since an accident last spring."),
]


class Para:
    """Stand-in rewriter: keeps the turn and adds a filler (a valid neutral edit)."""
    def __init__(self, suffix=" you know ."):
        self.suffix, self.calls = suffix, 0

    def rewrite(self, prompts, attempt):
        self.calls += len(prompts)
        return [re.search(r"TARGET turn \(\w+\):\n(.*)", m[1]["content"], re.S).group(1) + self.suffix
                for m in prompts]


def test_only_carried_sentences_are_used():
    tasks = probe.carried_sentences(VISITS)
    assert [t["statement"] for t in tasks] == ["The patient reports sharp knee swelling after jogging.",
                                               "She reports migraine headaches since an accident last spring."]
    assert all(t["turn"] == 1 for t in tasks)          # the generic "agrees with the plan" is left out


def test_three_paired_conditions(tmp_path):
    st, tr, counts = probe.build(VISITS, Para(), tmp_path / "cache.jsonl")
    assert counts["sentences"] == 2 and len(st) == 6
    by = probe_eval.split_probe(st)
    assert [s["is_error"] for s in by["swap"]] == [True, True]
    assert not any(s["is_error"] for s in by["original"] + by["neutral"])
    trs = {t["visit_id"]: t for t in tr}
    assert trs["V1~swap"]["turns"] == VISITS[1]["turns"]          # another visit's transcript
    assert trs["V2~swap"]["turns"] == VISITS[0]["turns"]          # cyclic
    neu = trs[by["neutral"][0]["visit_id"]]
    changed = [a for a, b in zip(neu["turns"], VISITS[0]["turns"]) if a != b]
    assert len(changed) == 1 and changed[0]["text"].endswith("you know .")


def test_cached_rebuild_needs_no_model(tmp_path):
    cache = tmp_path / "cache.jsonl"
    first = probe.build(VISITS, Para(), cache)
    assert probe.build(VISITS, None, cache) == first


def test_cut_off_rewrite_is_rejected(tmp_path):
    # keeps the fact and passes the generator's checks, but the rest of the turn is gone
    tail = " and then we went to the beach and walked along the shore for a while before dinner ."
    visits = [_visit("V1", "sharp knee swelling after jogging ." + tail,
                     "The patient reports sharp knee swelling after jogging."), VISITS[1]]

    class Cut:
        def rewrite(self, prompts, attempt):
            return ["sharp knee swelling after jogging and then we went to the beach ." if "knee" in m[1]["content"].split("TARGET")[-1]
                    else re.search(r"TARGET turn \(\w+\):\n(.*)", m[1]["content"], re.S).group(1) + " you know ."
                    for m in prompts]
    st, _, counts = probe.build(visits, Cut(), tmp_path / "cache.jsonl")
    assert counts["rejected:shorter than the original turn"] == probe.ATTEMPTS
    assert {s["base_visit"] for s in st} == {"V2"}


def test_late_attempt_is_accepted(tmp_path):
    # the generator stops after 3 tries; the probe keeps sampling, and the same check decides
    class Late(Para):
        def rewrite(self, prompts, attempt):
            if attempt < 5:
                return [re.search(r"TARGET turn \(\w+\):\n(.*)", m[1]["content"], re.S).group(1) for m in prompts]
            return super().rewrite(prompts, attempt)
    st, _, counts = probe.build(VISITS, Late(), tmp_path / "cache.jsonl")
    assert probe.ATTEMPTS > 5 and counts["accepted_attempt5"] == 2 and len(st) == 6
    assert counts["rejected:unchanged or empty"] == 10 and counts["attempts"] == probe.ATTEMPTS
    _, _, few = probe.build(VISITS, Late(), tmp_path / "cache3.jsonl", attempts=3)
    assert few.get("sentences", 0) == 0 and few["dropped_no_rewrite"] == 2


def test_unpaired_probe_is_refused(tmp_path):
    st, _, _ = probe.build(VISITS, Para(), tmp_path / "cache.jsonl")
    with pytest.raises(ValueError, match="not paired"):
        probe_eval.split_probe([s for s in st if s["id"] != st[-1]["id"]])


def test_report_reads_shortcuts():
    dev = [{"id": f"d{i}", "is_error": i < 2} for i in range(22)]
    dev_scores = np.array([0.9, 0.8] + [0.1] * 20)                 # threshold 0.1: 1 control may be flagged
    rows = [{"base_visit": f"V{i % 4}"} for i in range(8)]
    probe_rows = {"original": rows, "swap": rows, "neutral": rows}
    ps = {"original": np.zeros(8), "swap": np.ones(8), "neutral": np.r_[np.ones(2), np.zeros(6)]}
    r = probe_eval.report(dev, dev_scores, probe_rows, ps, np.ones(22, bool), n_boot=50)
    assert r["swap_flagged"]["value"] == 1.0 and r["swap_higher"]["value"] == 1.0
    assert r["neutral_excess"]["value"] == pytest.approx(0.25)
    assert r["neutral_higher"]["value"] == pytest.approx((2 + 0.5 * 6) / 8)
