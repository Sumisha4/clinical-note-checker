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
    assert prompts.parse_rating("about 40 to 60") is None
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
