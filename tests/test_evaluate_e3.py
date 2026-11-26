import json

import numpy as np
import pytest

from notecheck import build_e3, evaluate_e3
from notecheck.baselines import common


def test_e3_of_record_matches_manifest_and_counts():
    st = evaluate_e3.load_statements()                        # refuses a file that differs from the manifest
    counts = json.loads((evaluate_e3.E3 / "e3_counts.json").read_text())
    assert len(st) == counts["statements"] and sum(s["is_error"] for s in st) == counts["edited_total"]
    assert len({s["id"] for s in st}) == len(st)
    assert {s["model"] for s in st} == {"claude-sonnet-5-5", "Qwen3-8B", "gemma-3-27b-it"}


def test_e3_is_not_rebuilt_in_place():
    with pytest.raises(SystemExit, match="built once"):
        build_e3.build(["data/e3/notes_claude.jsonl"])


def test_runner_finds_e3_without_labels():
    st, tr = common.test_set_paths("e3")
    visits = common.load_items(st, tr)
    assert sum(len(v["statements"]) for v in visits) == len(evaluate_e3.load_statements())
    assert all(set(s) == {"id", "statement"} for v in visits for s in v["statements"])


def test_report_perfect_and_constant_scores():
    st = evaluate_e3.load_statements()
    err = np.array([s["is_error"] for s in st], float)
    perfect = evaluate_e3.report(st, err, versus=np.zeros(len(st)), n_boot=50)
    assert perfect["detected_at_5pct"]["value"] == 1.0 and perfect["false_flag_rate"] == 0.0
    assert all(v["rate"] == 1.0 for v in perfect["by_type"].values())
    assert perfect["vs"]["detected_at_5pct"]["diff"] == 1.0
    flat = evaluate_e3.report(st, np.zeros(len(st)), n_boot=20)
    assert flat["detected_at_5pct"]["value"] == 0.0
