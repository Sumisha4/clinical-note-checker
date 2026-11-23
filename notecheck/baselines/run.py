"""Run one baseline and write its scores.

Development (any labelled or unlabelled statements file):
    python -m notecheck.baselines.run --system claude --statements dev.jsonl --transcripts dev_tr.jsonl --out runs/dev/claude_v1.jsonl

Test run, once per system and set (plan section 5), with the prompt pinned in FINAL_PROMPTS:
    python -m notecheck.baselines.run --system claude --test-set e1 --parallel 4 --out results/test/claude_e1.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import common

# Final prompt of each prompted system, chosen on the development set only (results/dev/dev_report.json).
# A test run uses this prompt; a prompted system with no entry cannot run on a test set.
FINAL_PROMPTS = {
    "claude": "v2",      # 75 of 119 planted errors against 72 for v1, 21 November 2026
}
PROMPTED = {"claude", "qwen"}


def build(a) -> common.Scorer:
    if a.system == "claude":
        from .prompted import ClaudeBackend, PromptedScorer
        return PromptedScorer(ClaudeBackend(effort=a.effort, parallel=a.parallel), a.prompt)
    if a.system == "qwen":
        from .prompted import HFChatBackend, PromptedScorer
        return PromptedScorer(HFChatBackend(model=a.hf_model, load_in_4bit=not a.no_4bit), a.prompt)
    if a.system == "lexical":
        from .factcheckers import LexicalScorer
        return LexicalScorer()
    if a.system == "minicheck":
        from .factcheckers import MiniCheckScorer
        return MiniCheckScorer()
    if a.system == "alignscore":
        from .factcheckers import AlignScoreScorer
        return AlignScoreScorer(a.alignscore_ckpt)
    if a.system == "checker":
        if not a.adapter:
            raise SystemExit("--system checker needs --adapter (the trained LoRA adapter directory)")
        from ..checker.score import CheckerScorer
        return CheckerScorer(a.adapter, load_in_4bit=not a.no_4bit)
    raise ValueError(a.system)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--system", required=True, choices=["claude", "qwen", "minicheck", "alignscore", "lexical", "checker"])
    ap.add_argument("--test-set", choices=common.TEST_SETS)
    ap.add_argument("--statements")
    ap.add_argument("--transcripts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", help="development runs: default v1; test runs use FINAL_PROMPTS")
    ap.add_argument("--effort", default="high", help="Claude only")
    ap.add_argument("--parallel", type=int, default=1, help="Claude only: statements of a visit scored side by side")
    ap.add_argument("--alignscore-ckpt")
    ap.add_argument("--hf-model", default="Qwen/Qwen3-8B", help="qwen only")
    ap.add_argument("--no-4bit", action="store_true", help="qwen and checker: load without 4-bit quantisation")
    ap.add_argument("--adapter", help="checker only: directory of the trained LoRA adapter")
    ap.add_argument("--limit", type=int, help="development only: score just the first N visits")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run of the same system")
    a = ap.parse_args()

    if a.test_set and a.system in PROMPTED:
        final = FINAL_PROMPTS.get(a.system)
        if final is None:
            ap.error(f"no final prompt is pinned for {a.system}: choose it on the development set and "
                     "add it to FINAL_PROMPTS before a test run")
        if a.prompt and a.prompt != final:
            ap.error(f"the final prompt for {a.system} is {final}; a test run cannot use {a.prompt}")
        a.prompt = final
    elif a.prompt is None:
        a.prompt = "v1"

    if a.test_set:
        st, tr = common.test_set_paths(a.test_set)
        if Path(a.out).exists() and not a.resume:
            sys.exit(f"{a.out} exists: each test set is run once per system. Use --resume only to "
                     "finish an interrupted run.")
    elif a.statements and a.transcripts:
        st, tr = a.statements, a.transcripts
    else:
        ap.error("give --test-set, or --statements and --transcripts")
    visits = common.load_items(st, tr)
    if a.limit:
        if a.test_set:
            ap.error("--limit is for development runs only")
        visits = visits[:a.limit]
    scorer = build(a)
    try:
        n = common.run(scorer, visits, a.out)
        print(f"wrote {n} scores to {a.out}")
    finally:
        usage = getattr(getattr(scorer, "backend", None), "usage", None)
        if usage:                                    # Claude: tokens billed by this run, also if it stopped early
            print(f"token usage: {usage}")
            if a.test_set:                           # kept beside the score file; a resumed run adds a new line
                with open(Path(a.out).with_name(Path(a.out).stem + "_usage.jsonl"), "a") as f:
                    f.write(json.dumps({**usage, "prompt": a.prompt, "effort": a.effort,
                                        "parallel": a.parallel}) + "\n")


if __name__ == "__main__":
    main()
