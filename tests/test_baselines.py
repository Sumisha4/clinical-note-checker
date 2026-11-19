import json

import pytest

from notecheck.baselines import common, prompts
from notecheck.baselines.prompted import PromptedScorer


def test_parse_rating():
    assert prompts.parse_rating("thinking...\nRATING: 85") == 85
    assert prompts.parse_rating("rating:0") == 0
    assert prompts.parse_rating("RATING: 10\nactually\nRATING: 70") == 70
    assert prompts.parse_rating(" 42 ") == 42
    assert prompts.parse_rating("RATING: 150") is None
    assert prompts.parse_rating("RATING: 1000") is None
    assert prompts.parse_rating("about 40 to 60") == 60          # fallback: last number on the last line
    assert prompts.parse_rating("**RATING:** 20") == 20
    assert prompts.parse_rating("RATING: <35>") == 35
    assert prompts.parse_rating("Rating - 5.") == 5
    assert prompts.parse_rating("<think>maybe 90</think>\nRATING: 15") == 15
    assert prompts.parse_rating("<think>still reasoning about turn 12") is None
    assert prompts.parse_rating("The statement is supported.\n10") == 10
    assert prompts.parse_rating("TURN: 12") is None                # a turn number is not a rating
    assert prompts.parse_rating("") is None


class Fake:
    name = "fake"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def sample(self, transcript, statement, prompt):
        self.calls += 1
        return self.replies[(self.calls - 1) % len(self.replies)]


def test_score_is_mean_of_five_ratings():
    s = PromptedScorer(Fake(["RATING: 10", "RATING: 20", "RATING: 30", "RATING: 40", "RATING: 100"]))
    r = s.score(["x"], "t")[0]
    assert r["ratings"] == [10, 20, 30, 40, 100] and r["score"] == 40 and r["prompt"] == "v1"


def test_unusable_replies_are_retried_then_fail_loudly():
    b = Fake([None, "no number", "RATING: 50"])
    r = PromptedScorer(b).score(["x"], "t")[0]
    assert r["ratings"] == [50] * 5 and b.calls == 15
    with pytest.raises(RuntimeError):
        PromptedScorer(Fake([None])).score(["x"], "t")


def test_prompt_contains_statement_and_numbered_transcript():
    from notecheck.transcripts import render
    t = render([{"n": 1, "speaker": "doctor", "text": "any fever?"}, {"n": 2, "speaker": "patient", "text": "no"}])
    assert prompts.transcript_block(t).endswith("[1] doctor: any fever?\n[2] patient: no")
    assert "Denies fever." in prompts.statement_block("Denies fever.")


def test_run_is_resumable_and_never_passes_labels(tmp_path):
    st, tr, out = tmp_path / "s.jsonl", tmp_path / "t.jsonl", tmp_path / "o.jsonl"
    st.write_text("".join(json.dumps({"id": f"s{i}", "visit_id": "v1" if i < 3 else "v2", "statement": f"st {i}",
                                      "is_error": True}) + "\n" for i in range(5)))
    tr.write_text("".join(json.dumps({"visit_id": v, "turns": [{"n": 1, "speaker": "doctor", "text": "hi"}]}) + "\n"
                          for v in ("v1", "v2")))
    visits = common.load_items(st, tr)
    assert [len(v["statements"]) for v in visits] == [3, 2]
    assert all(set(s) == {"id", "statement"} for v in visits for s in v["statements"])

    class Const:
        name = "const"
        seen = 0

        def score(self, statements, transcript):
            Const.seen += len(statements)
            return [{"score": 1.0} for _ in statements]

    out.write_text(json.dumps({"id": "s0", "system": "const", "score": 1.0}) + "\n")   # interrupted earlier
    assert common.run(Const(), visits, out, batch=2) == 4 and Const.seen == 4
    assert common.run(Const(), visits, out) == 0
    assert sorted(r["id"] for r in common.read_jsonl(out)) == [f"s{i}" for i in range(5)]


def test_local_backend_samples_in_one_call():
    class Many:
        name = "many"
        calls = 0

        def sample_many(self, transcript, statement, prompt, n):
            Many.calls += 1
            return ["RATING: 10", "junk", "RATING: 30", "RATING: 50", "RATING: 70"][:n]

        def sample(self, transcript, statement, prompt):
            return "RATING: 90"

    r = PromptedScorer(Many()).score(["x"], "t")[0]
    assert Many.calls == 1 and r["ratings"] == [10, 30, 50, 70, 90]     # the unusable one is redrawn singly


def test_v2_prompt_parses():
    assert "TURN:" in prompts.statement_block("x", "v2")
    assert prompts.parse_rating("TURN: 12\nchecked\nRATING: 35") == 35


def test_dev_threshold_and_detection():
    import numpy as np
    from notecheck import dev_eval
    controls = np.arange(100.0)                    # 5% of 100 = 5 controls may be flagged
    t = dev_eval.threshold_at(controls)
    assert (controls > t).sum() == 5
    assert (np.zeros(40) > dev_eval.threshold_at(np.zeros(40))).sum() == 0      # ties are never flagged
    st = [{"id": f"c{i}", "is_error": False, "error_type": "control"} for i in range(40)]
    st += [{"id": "e1", "is_error": True, "error_type": "negation"}, {"id": "e2", "is_error": True, "error_type": "negation"}]
    sc = {f"c{i}": i / 100 for i in range(40)} | {"e1": 0.99, "e2": 0.01}
    r = dev_eval.report(st, sc)
    assert r["by_type"]["negation"] == {"n": 2, "detected": 1, "rate": 0.5} and r["false_flag_rate"] <= 0.05


def test_dev_set_is_built_and_balanced():
    import json
    from notecheck.baselines.common import ROOT, read_jsonl
    st = read_jsonl(ROOT / "data/dev/dev_statements.jsonl")
    tr = {t["visit_id"] for t in read_jsonl(ROOT / "data/dev/dev_transcripts.jsonl")}
    counts = json.loads((ROOT / "data/dev/dev_counts.json").read_text())
    assert len(st) == counts["statements"] and {s["visit_id"] for s in st} == tr
    e1 = set(json.loads((ROOT / "data/eval/aci_splits.json").read_text())["e1_test_visits"])
    assert not ({s["base_visit"] for s in st} & e1)                     # no test visit in the development set
    assert all(s["is_error"] == (s["error_type"] != "control") for s in st)


def test_lexical_floor():
    from notecheck.baselines.factcheckers import LexicalScorer
    r = LexicalScorer().score(["Denies fever and chills.", "Started metformin 500 mg.", "The."], "[1] doctor: any fever or chills ?\n[2] patient: no")
    assert r[0]["score"] == pytest.approx(1 / 3)      # 'denies' is not in the transcript; fever, chills are
    assert r[1]["score"] == 1.0 and r[2]["score"] == 0.0
