"""Write the figure data of the report from the result files of record (rule 4).

    .venv/bin/python report/make_data.py

Writes report/data/*.dat (whitespace-separated, read by pgfplots). Every plotted number comes
from a file under results/; nothing is typed in. Rerun after new score files arrive.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = Path(__file__).resolve().parent / "data"


def curves(set_name: str, systems: list[str]) -> None:
    rows = {}
    for s in systems:
        f = RES / "test" / f"{s}_{set_name}_report.json"
        if s == "checker":  # our checker (cf_full): its report is the primary variant of the experiment-2 file
            f = RES / "test" / f"cf_full_vs_cf_full_noneutral_{set_name}.json"
        if f.exists():
            rows[s] = json.loads(f.read_text())["variants"]["primary"]["recall_curve_pct_0_to_30"]
    if not rows:
        return
    names = list(rows)
    lines = ["budget " + " ".join(names)]
    for b in range(31):
        lines.append(f"{b} " + " ".join(f"{100 * rows[n][b]:.2f}" for n in names))
    (OUT / f"curve_{set_name}.dat").write_text("\n".join(lines) + "\n")


def e3_types(systems: list[str]) -> None:
    types = ["attribution", "negation", "wrong_value", "not_mentioned"]
    have = {}
    for s in systems:
        f = RES / "test" / f"{s}_e3_report.json"
        if f.exists():
            have[s] = json.loads(f.read_text())["by_type"]
        elif s == "checker":
            have[s] = json.loads((RES / "test" / "final_scores_cf_full.json").read_text())["e3"]["systems"]["checker_cf_full"]["by_type"]
    lines = ["type " + " ".join(have)]
    for i, t in enumerate(types):
        lines.append(f"{i} " + " ".join(f"{100 * have[s][t]['rate']:.1f}" for s in have))
    (OUT / "e3_types.dat").write_text("\n".join(lines) + "\n")


def dev_types() -> None:
    r = json.loads((RES / "dev" / "dev_report.json").read_text())
    c = json.loads((RES / "dev" / "checker_dev_report.json").read_text())
    a = json.loads((RES / "dev" / "alignscore_dev_report.json").read_text())
    systems = {"lexical": r["lexical_dev"], "qwen": r["qwen_v1"], "alignscore": a["alignscore_dev"],
               "minicheck": r["minicheck_dev"], "claude": r["claude_v2"], "checker": c["checker_cf_full"]}
    types = ["attribution", "negation", "wrong_value", "not_mentioned", "all"]
    lines = ["type " + " ".join(systems)]
    for i, t in enumerate(types):
        lines.append(f"{i} " + " ".join(str(systems[s]["by_type"][t]["detected"]) for s in systems))
    (OUT / "dev_types.dat").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    systems = ["claude", "minicheck", "lexical", "alignscore", "qwen", "checker"]
    for s in ("e1", "e2"):
        curves(s, systems)
    e3_types(systems)
    dev_types()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
