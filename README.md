# Clinical note checker

Code for *Counterfactual Training for Small Clinical Note Checkers* (Generative AI Engineering,
Milestone 2 revised). This repository currently covers step 1 of the plan, "Freeze the
evaluation": the E1 and E2 test sets, their answer keys, and the analysis code.

## Setup

```bash
/opt/miniconda3/bin/python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
scripts/fetch_data.sh          # clones the three public sources at pinned commits into data/raw
.venv/bin/python -m notecheck.freeze   # rebuilds E1 and E2 and checks them against the frozen manifest
.venv/bin/python -m pytest -q
```

## What is here

| Path | Contents |
|---|---|
| `docs/answer_keys.md` | The answer-key rules, the choices still to be agreed, and all counts |
| `data/eval/e1_statements.jsonl`, `e2_statements.jsonl` | One labelled note statement per line |
| `data/eval/e1_transcripts.jsonl`, `e2_transcripts.jsonl` | Transcripts as numbered, speaker-labelled turns |
| `data/eval/aci_splits.json` | ACI-Bench visits: 54 E1 test, 20 development, 133 training pool |
| `data/eval/MANIFEST.json` | Source commits, file hashes and counts of the frozen sets |
| `notecheck/build_e1.py`, `build_e2.py` | Builders implementing the answer-key rules |
| `notecheck/metrics.py` | Review-budget recall, recall curve, precision-recall area |
| `notecheck/stats.py` | Paired bootstrap over visits, H1 and H2 decisions, Holm correction |
| `notecheck/evaluate.py` | Scores a system's output on E1 or E2 |
| `notecheck/transcripts.py` | Turn numbering; `render()` gives the transcript text every system receives |

## Scoring a system

A system writes one line per statement, `{"id": ..., "score": ...}`, where a higher score means
more likely wrong. Every statement of the set must be scored once.

```bash
.venv/bin/python -m notecheck.evaluate --set e1 --scores runs/ours_e1.jsonl --versus runs/minicheck_e1.jsonl
```

The report gives review-budget recall at 10% with its interval, the recall curve from 0% to 30%,
precision-recall area, the paired difference against `--versus` with the H1 and H2 decisions,
and for E2 the clinician ceiling.

## Protocol

Each test set is run once per system and every result is reported (plan section 5). Do not run
a system on E1 or E2 while developing it; use the 20 development visits. The tests exercise the
scoring code with seeded random numbers only.

## Baselines

`notecheck/baselines/` runs the compared systems of Table 1 through one interface (statement plus
numbered transcript in, score out). Extra packages per system: `anthropic` (Claude),
`transformers accelerate bitsandbytes` (Qwen3-8B), `minicheck[llm]` (MiniCheck), AlignScore from
its repository with `--no-deps` (its pins predate torch 2) plus `pytorch-lightning scikit-learn nltk` and
its checkpoint.

```bash
.venv/bin/python -m notecheck.baselines.run --system minicheck --statements dev.jsonl --transcripts dev_tr.jsonl --out runs/dev/minicheck.jsonl
```

Prompt candidates live in `notecheck/baselines/prompts.py` (up to five per system, chosen on
development data). A test run uses `--test-set e1` or `e2` and refuses to overwrite an existing
output.
