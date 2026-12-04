"""Build note_checker_demo.html: a self-contained viewer over saved development-set scores.

Uses only development data (never E1/E2/E3). Run from the repository root:
    python3 demo/build_demo.py
"""
import json, re, sys, collections
from pathlib import Path

repo = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
here = Path(__file__).parent

def jl(p):
    return [json.loads(l) for l in open(repo / p)]

statements = jl("data/dev/dev_statements.jsonl")
transcripts = {t["visit_id"]: t for t in jl("data/dev/dev_transcripts.jsonl")}
ours = {r["id"]: r["score"] for r in jl("results/dev/checker_cf_full.jsonl")}
mini = {r["id"]: r["score"] for r in jl("results/dev/minicheck_dev.jsonl")}
report = json.load(open(repo / "results/dev/checker_dev_report.json"))
thr = {"ours": report["checker_cf_full"]["threshold"], "mini": report["minicheck_dev"]["threshold"]}

# original text of each edited turn, taken from a sibling variant of the same base visit
by_base = collections.defaultdict(list)
for t in transcripts.values():
    by_base[t["base_visit"]].append(t)

def edited_turn(edit):
    m = re.match(r"turn (\d+)", edit or "")
    return int(m.group(1)) if m else None

visits = []
for vid, t in transcripts.items():
    n = edited_turn(t["edit"])
    original = None
    for sib in by_base[t["base_visit"]]:
        if sib["visit_id"] != vid and edited_turn(sib["edit"]) != n:
            original = next((u["text"] for u in sib["turns"] if u["n"] == n), None)
            if original:
                break
    sents = [s for s in statements if s["visit_id"] == vid]
    visits.append({
        "id": vid, "base": t["base_visit"], "type": t["template"], "edit": t["edit"],
        "turn": n, "original": original,
        "turns": [[u["n"], u["speaker"], u["text"]] for u in t["turns"]],
        "sents": [{"id": s["id"], "text": s["statement"], "error": s["is_error"],
                   "kind": s["error_type"], "ours": ours[s["id"]], "mini": mini[s["id"]]}
                  for s in sents],
    })

order = {"attribution": 0, "negation": 1, "wrong_value": 2, "not_mentioned": 3}
visits.sort(key=lambda v: (order.get(v["type"], 9), v["id"]))
# hand-checked demo examples: the fact is stated only in the edited turn
FEATURED = ["D2N084~attribution1", "D2N070~negation1", "D2N079~wrong_value1", "D2N087~not_mentioned2"]
data = {"visits": visits, "thr": thr, "featured": FEATURED,
        "summary": {k: report[r]["by_type"] for k, r in [("ours", "checker_cf_full"), ("mini", "minicheck_dev")]}}

html = (here / "template.html").read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
(here / "note_checker_demo.html").write_text(html)
print(f"wrote note_checker_demo.html: {len(visits)} visits, {len(statements)} sentences, thresholds {thr}")
