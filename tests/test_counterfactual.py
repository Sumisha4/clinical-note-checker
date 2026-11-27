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


def test_a_rewrite_cut_off_at_the_token_cap_is_rejected():
    task = {"type": "neutral", "unique": ["wheezing", "night"], "statement": "Wheezing at night."}
    old = "i get wheezing at night when i lie down"
    assert cf.check(task, old, "so , i get wheezing at night when i lie down") is None
    assert cf.check(task, old, cf.clean(cf.CUT_OFF + "so , i get wheezing at night when i", "patient")) \
        == "cut off at the token cap"


def test_hf_rewriter_flags_replies_that_reach_the_cap_and_keeps_order():
    import torch

    EOS, PAD = 1, 0

    class Tok:
        pad_token_id, eos_token_id = PAD, EOS

        def apply_chat_template(self, m, **kw):
            return m[1]["content"]

        def __call__(self, texts, **kw):
            n = max(len(t) for t in texts)
            ids = torch.tensor([[PAD] * (n - len(t)) + [5] * len(t) for t in texts])

            class Enc(dict):
                def to(self, device):
                    return self
            return Enc(input_ids=ids)

        def decode(self, row, skip_special_tokens=True):
            return "x" * sum(int(t) not in (EOS, PAD) for t in row)

    class Model:
        device = "cpu"
        generation_config = type("G", (), {"eos_token_id": [EOS, 9]})()

        def generate(self, input_ids, max_new_tokens, **kw):
            rows = []
            for r in input_ids:
                want = int((r != PAD).sum())              # a prompt of length L asks for L tokens
                row = [7] * min(want, max_new_tokens)
                row += [EOS] if want < max_new_tokens else []
                rows.append(row)
            w = max(map(len, rows))
            rows = [r + [PAD] * (w - len(r)) for r in rows]
            return torch.cat([input_ids, torch.tensor(rows)], dim=1)

    rw = object.__new__(cf.HFRewriter)
    rw.tok, rw.model, rw.batch_size, rw.max_new_tokens = Tok(), Model(), 2, 4
    prompts = [[{}, {"content": "a" * n}] for n in (6, 2, 3, 1)]
    out = rw.rewrite(prompts, attempt=0)
    assert out[0].startswith(cf.CUT_OFF)                  # wanted 6 tokens, cap 4, no end token
    assert out[1:] == ["xx", "xxx", "x"]                  # finished replies, in the input order


def test_shards_split_the_tasks_without_overlap():
    from notecheck.counterfactual import in_shard
    tasks = [{"visit": f"V{i}", "type": "negation", "statement": "s", "turn": i} for i in range(200)]
    parts = [{t["visit"] for t in tasks if in_shard(t, (i, 3))} for i in range(3)]
    assert sum(map(len, parts)) == 200 and not (parts[0] & parts[1] or parts[1] & parts[2] or parts[0] & parts[2])
    assert all(in_shard(t, None) for t in tasks)


def test_generate_rewrites_only_its_shard_and_assembles_from_the_cache(tmp_path):
    from notecheck import counterfactual as cf

    class Echo:
        calls = 0
        def rewrite(self, prompts, attempt):
            Echo.calls += len(prompts)
            return ["x"] * len(prompts)

    turns = [{"n": i, "speaker": "doctor", "text": f"the patient has {i} mg of drug number {i} today"} for i in range(1, 30)]
    visits = [{"id": f"V{j}", "source": "aci", "turns": turns, "note": "The patient takes 5 mg. No fever."} for j in range(6)]
    total = len(cf.generate(visits, None, None)[1]) and sum(
        v for k, v in cf.generate(visits, None, None)[1].items() if k.startswith("tried_") and "source" not in k)
    for i in range(2):
        cf.generate(visits, Echo(), tmp_path / f"c{i}.jsonl", shard=(i, 2))
    assert Echo.calls >= total            # every task tried once at least, across the two shards
    joined = tmp_path / "all.jsonl"
    joined.write_text((tmp_path / "c0.jsonl").read_text() + (tmp_path / "c1.jsonl").read_text())
    before = Echo.calls
    cf.generate(visits, None, joined)     # assembling calls no model
    assert Echo.calls == before
