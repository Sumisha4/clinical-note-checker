import json

import pytest

from notecheck.checker import data
from notecheck.checker.model import answer_ids, encode

PILOT_ST = data.ROOT / "data/train/pilot_statements.jsonl"
PILOT_TR = data.ROOT / "data/train/pilot_transcripts.jsonl"


def test_pilot_loads_with_labels_from_training_pool_only():
    ex = data.load(PILOT_ST, PILOT_TR)
    assert len(ex) == 3234
    assert sum(e["answer"] == data.UNSUPPORTED for e in ex) == 1078
    assert {e["base_visit"] for e in ex} <= data.training_pool()
    assert all(e["answer"] == (data.SUPPORTED if e["error_type"] == "control" else data.UNSUPPORTED) for e in ex)
    assert ex[0]["transcript"].startswith("[1] ")


def test_refuses_development_and_test_visits(tmp_path):
    for path in ("data/dev/dev_statements.jsonl", "data/dev/dev_transcripts.jsonl"):
        assert (data.ROOT / path).exists()
    with pytest.raises(ValueError, match="not in the training pool"):
        data.load(data.ROOT / "data/dev/dev_statements.jsonl", data.ROOT / "data/dev/dev_transcripts.jsonl")
    # one E1 test visit disguised as a training file
    e1 = json.loads(data.SPLITS.read_text())["e1_test_visits"][0]
    (tmp_path / "t.jsonl").write_text(json.dumps({"visit_id": "v", "base_visit": e1, "turns": []}) + "\n")
    (tmp_path / "s.jsonl").write_text(json.dumps({"id": "x", "visit_id": "v", "statement": "s",
                                                  "is_error": False, "error_type": "control"}) + "\n")
    with pytest.raises(ValueError):
        data.load(tmp_path / "s.jsonl", tmp_path / "t.jsonl")


def test_split_holds_out_whole_visits():
    ex = data.load(PILOT_ST, PILOT_TR)
    tr, va = data.split_by_visit(ex, 0.1, seed=0)
    assert len(tr) + len(va) == len(ex)
    assert not {e["base_visit"] for e in tr} & {e["base_visit"] for e in va}
    assert len({e["base_visit"] for e in va}) == 13
    assert data.split_by_visit(ex, 0.1, seed=0)[1] == va          # deterministic


class FakeTok:
    """Whitespace tokenizer with a chat template, enough to test encode()."""

    def __init__(self):
        self.vocab = {}

    def _id(self, w):
        return self.vocab.setdefault(w, len(self.vocab))

    def apply_chat_template(self, msgs, add_generation_prompt, enable_thinking, tokenize):
        return " ".join(m["content"] for m in msgs) + " <assistant>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [self._id(w) for w in text.split()]}


def test_encode_puts_loss_on_the_answer_token_only():
    tok = FakeTok()
    yes, no = answer_ids(tok)
    ex = {"transcript": "[1] doctor: hi", "statement": "The patient is well.", "answer": data.UNSUPPORTED}
    enc = encode(tok, ex)
    assert enc["input_ids"][-1] == no
    assert enc["labels"][-1] == no and set(enc["labels"][:-1]) == {-100}
    assert len(enc["labels"]) == len(enc["input_ids"])
    assert encode(tok, {**ex, "answer": data.SUPPORTED})["labels"][-1] == yes
    assert encode(tok, ex, max_len=5) is None
