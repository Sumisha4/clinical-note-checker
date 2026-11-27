import shutil

from notecheck import error_analysis, final_scores
from notecheck.evaluate import ROOT, load_statements


def test_decisions_and_missing_files(tmp_path):
    for s in ("e1", "e2"):
        shutil.copy(ROOT / f"results/test/claude_{s}.jsonl", tmp_path / f"ours_{s}.jsonl")
        shutil.copy(ROOT / f"results/test/claude_{s}.jsonl", tmp_path / f"claude_{s}.jsonl")
        shutil.copy(ROOT / f"results/test/minicheck_{s}.jsonl", tmp_path / f"minicheck_{s}.jsonl")
    rep = final_scores.run("ours", baselines=("claude", "minicheck", "qwen"), results=tmp_path, n_boot=50, e3=False)
    # identical to Claude: difference 0 everywhere, so H2 holds; H1 fails on E1 (Claude is level with MiniCheck)
    assert all(v["diff"] == 0 and v["holds"] for v in rep["h2"]["per_set"].values()) and rep["h2"]["supported"]
    assert rep["h1"]["complete"] and not rep["h1"]["supported"]
    assert len(rep["missing"]) == 2 and rep["secondary_holm"] == []
    assert "H2 (ours - claude): supported" in final_scores.table(rep)


def test_error_analysis_categories_cover_every_target():
    st = load_statements("e2")
    cats = error_analysis.categories("e2", st)
    assert cats["target (critical, 3+ of 5)"].sum() == sum(s["is_target"] for s in st) == 629
    assert sum(m.sum() for g, m in cats.items() if g.startswith("target by note model")) == 629


def test_e3_systems_comparisons_and_holm(tmp_path):
    import json

    import numpy as np

    from notecheck import evaluate_e3
    st = evaluate_e3.load_statements()
    rng = np.random.default_rng(0)
    for name, noise in (("ours", 0.3), ("minicheck", 1.0), ("lexical", 3.0)):
        with open(tmp_path / f"{name}_e3.jsonl", "w") as f:
            for s in st:
                f.write(json.dumps({"id": s["id"], "score": float(s["is_error"]) + noise * rng.random()}) + "\n")
    rep = final_scores.run("ours", baselines=("minicheck", "lexical", "claude"), sets=(), results=tmp_path, n_boot=50)
    e3 = rep["e3"]
    assert set(e3["systems"]) == {"ours", "minicheck", "lexical"} and len(e3["missing"]) == 1
    assert e3["systems"]["ours"]["detected_at_5pct"]["value"] == 1.0
    assert e3["comparisons"]["lexical"]["diff"] > 0
    assert [(h["set"], h["versus"]) for h in rep["secondary_holm"]] == [("e3", "minicheck"), ("e3", "lexical")]
    assert "E3, errors detected" in final_scores.table(rep)
