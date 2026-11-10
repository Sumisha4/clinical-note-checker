"""Answer-key rules, on hand-made cases and on the frozen E1/E2 files."""
import json

import numpy as np
import pytest

from notecheck import build_e1, build_e2, evaluate, transcripts
from notecheck.evaluate import EVAL, MANIFEST, sha256

INS = '<insert class="ins cts-1" data-cid="1">{}</insert>'
DEL = '<delete class="del cts-1" data-cid="2">{}</delete>'


# ---- transcripts ---------------------------------------------------------

def test_aci_turns_numbered_and_continued():
    t = transcripts.aci_turns("[doctor] hi .\n[patient] hello\nstill me\n\n[doctor] ok")
    assert [(x["n"], x["speaker"], x["text"]) for x in t] == [
        (1, "doctor", "hi ."), (2, "patient", "hello still me"), (3, "doctor", "ok")]
    assert transcripts.render(t).splitlines()[1] == "[2] patient: hello still me"


# ---- E1 rules ------------------------------------------------------------

def test_e1_scaffolding_is_removed():
    assert build_e1.clean_statement('", "Physical_Exam": "• Cardiovascular: murmur.') == (
        "• Cardiovascular: murmur.", "Physical_Exam")
    assert build_e1.clean_statement('", "Past_History_Social": "", "Past_History_Family": ""}')[0] == ""
    assert build_e1.clean_statement('{"Chief_Complaint": "Back pain.')[0] == "Back pain."
    assert build_e1.clean_statement('He is getting his life "together."') == (
        'He is getting his life "together."', None)


# ---- E2 rules ------------------------------------------------------------

def test_e2_visit_id():
    assert build_e2.visit_id("day1_consultation010") == "day1_consultation10"
    assert build_e2.visit_id("day1_consultation01") == "day1_consultation01"
    assert build_e2.visit_id("day5_consultation10") == "day5_consultation10"


def test_e2_statement_list_prefixes_and_continuations():
    items = build_e2.parse_statement_list(" ! no fever\n - going\r\nevery hour\n ! x")
    assert [(i["critical"], i["text"]) for i in items] == [
        (True, "no fever"), (False, "going every hour"), (True, "x")]
    assert build_e2.parse_statement_list("") == []


def test_e2_token_match_is_contiguous_and_word_level():
    tk = build_e2.tokens
    assert build_e2.tokens_match(tk("no "), tk("no vomiting"))
    assert build_e2.tokens_match(tk("Feeling feverish - no fever."), tk("no fever"))
    assert not build_e2.tokens_match(tk("no"), tk("normal food colour"))     # not a substring test
    assert not build_e2.tokens_match(tk("fever no"), tk("no fever"))
    assert not build_e2.tokens_match(tk("."), tk("anything"))


def test_e2_deletions_are_located_in_the_right_statement():
    note = "no fever.\nNausea, no vomiting.\nnon smoker."
    post = ("<p>" + INS.format("3/7&nbsp;diarrhoea") + "<br />no fever.<br />Nausea, "
            + DEL.format("no ") + "vomiting" + INS.format("&nbsp;after&nbsp;milk") + ".<br />"
            + DEL.format("non smoker.") + "</p>")
    segs, exact = build_e2.deleted_segments(note, post)
    assert exact
    assert dict(segs) == {1: ["no"], 2: ["non smoker."]}


def test_e2_deletion_spanning_two_statements_is_split():
    note = "first line.\nsecond line."
    post = "<p>first " + DEL.format("line.<br />second") + " line.</p>"
    segs, exact = build_e2.deleted_segments(note, post)
    assert exact and dict(segs) == {0: ["line."], 1: ["second"]}


# ---- frozen files ----------------------------------------------------------

@pytest.fixture(scope="module")
def manifest():
    return json.loads(MANIFEST.read_text())


def test_frozen_files_match_manifest(manifest):
    for name, meta in manifest["files"].items():
        assert sha256(EVAL / name) == meta["sha256"], name


def test_e1_reproduces_the_published_counts(manifest):
    c = manifest["counts"]["E1"]
    # README of amazon-science/acibench-hallucination-annotations and Table 2 of the plan
    assert (c["visits"], c["claims"], c["claims_error"]) == (54, 12630, 265)
    assert (c["claims_Hallucination"], c["claims_Inference"], c["claims_Misunderstanding"]) == (106, 87, 72)
    assert (c["severity_High"], c["severity_Low"], c["severity_NMR"]) == (87, 138, 40)
    assert c["rows_dropped_unlabelled"] == 1


def test_e1_file_is_consistent(manifest):
    st = evaluate.load_statements("e1")
    c = manifest["counts"]["E1"]
    assert len(st) == c["statements"] and len({s["id"] for s in st}) == len(st)
    assert sum(s["n_error_claims"] for s in st) == 265
    assert sum(s["n_claims"] for s in st) == 12630 - c["claims_dropped_scaffolding"]
    for s in st:
        assert s["is_error"] == (s["n_error_claims"] > 0)
        assert s["is_target"] == any(e["severity"] == "High" for e in s["errors"])
        assert not (s["is_target"] and not s["is_error"])
        assert s["is_error"] == (s["is_error_no_inference"] or s["inference_only"])
        assert '":' not in s["statement"]
    tr = {json.loads(l)["visit_id"] for l in open(EVAL / "e1_transcripts.jsonl")}
    assert {s["visit_id"] for s in st} == tr and len(tr) == 54


def test_e2_file_is_consistent(manifest):
    st = evaluate.load_statements("e2")
    c = manifest["counts"]["E2"]
    assert (c["visits"], c["notes"], c["rows_model"]) == (57, 228, 1140)   # Table 2: 228 notes, 5 clinicians each
    assert len({s["id"] for s in st}) == len(st) == c["statements"]
    assert len({s["note_id"] for s in st}) == 228
    for s in st:
        assert len(s["marks"]) == 5
        assert s["n_incorrect"] == sum(m["incorrect"] for m in s["marks"].values())
        assert s["is_error"] == (s["n_incorrect"] >= 3)
        assert s["is_target"] == (s["n_critical"] >= 3)
        assert all(m["incorrect"] or not m["critical"] for m in s["marks"].values())
    tr = {json.loads(l)["visit_id"] for l in open(EVAL / "e2_transcripts.jsonl")}
    assert {s["visit_id"] for s in st} == tr and len(tr) == 57


def test_e2_known_example():
    # day1_consultation01, model_1, evaluator_1 deleted "normal food colour." and listed it as critical
    st = {s["id"]: s for s in evaluate.load_statements("e2")}
    s = next(v for v in st.values() if v["note_id"] == "day1_consultation01-model_1"
             and v["statement"] == "normal food colour.")
    assert s["marks"]["evaluator_1"] == {"incorrect": True, "critical": True}
    clean = next(v for v in st.values() if v["note_id"] == "day1_consultation01-model_1"
                 and v["statement"] == "no alcohol.")
    assert clean["marks"]["evaluator_1"] == {"incorrect": False, "critical": False}


def test_report_runs_end_to_end_on_random_scores(tmp_path):
    # seeded random numbers only: exercises the pipeline without running any system on a test set
    for name in ("e1", "e2"):
        st = evaluate.load_statements(name)
        rng = np.random.default_rng(0)
        p = tmp_path / f"{name}.jsonl"
        p.write_text("".join(json.dumps({"id": s["id"], "score": float(rng.random())}) + "\n" for s in st))
        sc = evaluate.load_scores(p, st)
        rep = evaluate.report(name, st, sc, versus=sc, n_boot=50)
        prim = rep["variants"]["primary"]
        assert prim["recall_at_10pct_vs"]["diff"] == 0
        assert len(prim["recall_curve_pct_0_to_30"]) == 31
        assert 0 <= prim["recall_at_10pct"]["value"] <= prim["max_recall_at_10pct"]
    assert set(evaluate.clinician_ceiling(st, sc)) == {f"evaluator_{i}" for i in range(1, 6)}
    with pytest.raises(ValueError):
        p.write_text(json.dumps({"id": st[0]["id"], "score": 1}) + "\n")
        evaluate.load_scores(p, st)
