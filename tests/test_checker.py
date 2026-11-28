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


def test_loads_outside_sources_but_not_aci_visits_disguised_as_them(tmp_path):
    def write(base, source):
        (tmp_path / "t.jsonl").write_text(json.dumps({"visit_id": "v", "base_visit": base, "source": source,
                                                      "turns": [{"n": 1, "speaker": "doctor", "text": "hi"}]}) + "\n")
        (tmp_path / "s.jsonl").write_text(json.dumps({"id": "x", "visit_id": "v", "base_visit": base,
                                                      "source": source, "statement": "s", "is_error": True,
                                                      "error_type": "negation"}) + "\n")
        return data.load(tmp_path / "s.jsonl", tmp_path / "t.jsonl")

    assert write("MTS-TrainingSet-12", "mts")[0]["answer"] == data.UNSUPPORTED
    assert write("MEDSYNTH-I10", "medsynth")[0]["base_visit"] == "MEDSYNTH-I10"
    e1 = json.loads(data.SPLITS.read_text())["e1_test_visits"][0]
    for base, source in ((e1, "mts"), (e1, "aci"), (e1, None), ("MTS-TrainingSet-12", "aci")):
        with pytest.raises(ValueError):
            write(base, source)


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


def test_anli_conversion_labels_and_groups_by_premise():
    from notecheck.checker import anli
    rows = [{"uid": "a", "premise": "Paris is in France.", "hypothesis": "Paris is French.", "label": 0},
            {"uid": "b", "premise": "Paris is in France.", "hypothesis": "Paris is big.", "label": 1},
            {"uid": "c", "premise": "Rome is in Italy.", "hypothesis": "Rome is in Spain.", "label": 2}]
    st, tr, counts = anli.convert(rows)
    assert [s["is_error"] for s in st] == [False, True, True]
    assert st[0]["base_visit"] == st[1]["base_visit"] != st[2]["base_visit"] and len(tr) == 2
    assert counts["errors"] == 2 and counts["control"] == 1


def test_anli_rows_load_as_training_examples(tmp_path):
    from notecheck.checker import anli
    st, tr, _ = anli.convert([{"uid": "a", "premise": "Rome is in Italy.", "hypothesis": "Rome is in Spain.", "label": 2}])
    (tmp_path / "s.jsonl").write_text("".join(json.dumps(s) + "\n" for s in st))
    (tmp_path / "t.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tr))
    ex = data.load(tmp_path / "s.jsonl", tmp_path / "t.jsonl")
    assert ex[0]["answer"] == data.UNSUPPORTED and ex[0]["transcript"] == "[1] passage: Rome is in Italy."


def test_anli_size_matched_sample_is_reproducible_and_mixes_cleanly(tmp_path):
    from notecheck.checker import anli
    rows = [{"uid": str(i), "premise": f"Premise {i // 3}.", "hypothesis": f"Claim {i}.", "label": i % 3} for i in range(60)]
    st, tr, _ = anli.convert(rows)
    a = anli.sample(st, tr, 20, seed=0)
    assert a == anli.sample(st, tr, 20, seed=0) and a != anli.sample(st, tr, 20, seed=1)
    assert len(a[0]) == 20 and {s["visit_id"] for s in a[0]} == {t["visit_id"] for t in a[1]}

    cf = [{"id": f"CF-{i}", "visit_id": "D2N001~cf", "base_visit": "D2N001", "source": "aci", "statement": "s",
           "is_error": False, "error_type": "control"} for i in range(5)]
    (tmp_path / "cf_statements.jsonl").write_text("".join(json.dumps(s) + "\n" for s in cf))
    (tmp_path / "cf_transcripts.jsonl").write_text(json.dumps({"visit_id": "D2N001~cf", "base_visit": "D2N001",
                                                              "source": "aci", "turns": []}) + "\n")
    anli._write(tmp_path, "anli", st, tr, {})
    import sys
    sys.argv = ["anli", "--out-dir", str(tmp_path), "--match", str(tmp_path / "cf")]
    anli.main()
    matched = anli._read(tmp_path / "anli_matched_statements.jsonl")
    both = anli._read(tmp_path / "cf_anli_statements.jsonl")
    assert len(matched) == 5 and len(both) == 10 and [s["id"] for s in both[:5]] == [s["id"] for s in cf]
