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

## Demo

`demo/note_checker_demo.html` is one file that runs offline: download it and open it in a
browser. It shows saved scores on the development set only (20 visits, 354 sentences, 119 planted
errors). It never shows E1, E2 or E3, and it doesn't load a model.

- **One visit**: the transcript and the note side by side, with our checker's score (`cf_full`)
  and MiniCheck's on every note sentence. A sentence is flagged when its score is above that
  system's threshold, set on the development set at 5% false flags (ours 0.438, MiniCheck 0.852).
  "Rank by suspicion" sorts the sentences, and "Reveal planted error" marks the edited transcript
  turn and shows its original text. The "Try" buttons open four hand-checked examples, one per
  error type. In the attribution example (D2N084), ours flags "He reports smoking once every
  week." and MiniCheck misses it.
- **Review queue**: all 354 sentences ranked by either system's score, with a dashed line at the
  threshold and counts by error type. Ours flags 76 of 119 errors and 9 of 235 correct sentences;
  MiniCheck flags 65 and 11.

To rebuild it after the development scores change:

```bash
python3 demo/build_demo.py   # reads data/dev/ and results/dev/, writes demo/note_checker_demo.html
```

`demo/template.html` is the page; the build script embeds the data into it.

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

## Trained checker (QLoRA on Qwen3-8B)

`notecheck/checker/` fine-tunes Qwen3-8B with LoRA on a 4-bit base. The model sees the same
system prompt and numbered transcript as the prompted baselines and answers one word, "Yes"
(supported) or "No". The score is P(No) from a single forward pass, so it is continuous.
Training data must come from the 133-visit training pool; `checker.data.load` refuses any
other visit. Ten percent of the training visits are held out for validation; the development
set is not read during training.

Extra packages where it runs: `torch transformers accelerate bitsandbytes peft`.

```bash
# debug run: a few steps on 64 examples
.venv/bin/python -m notecheck.checker.train --statements data/train/pilot_statements.jsonl \
  --transcripts data/train/pilot_transcripts.jsonl --out runs/checker/debug --max-steps 20 --limit 64
# full run on the pilot data
.venv/bin/python -m notecheck.checker.train --statements data/train/pilot_statements.jsonl \
  --transcripts data/train/pilot_transcripts.jsonl --out runs/checker/pilot
# score the development set with the trained adapter, then report
.venv/bin/python -m notecheck.baselines.run --system checker --adapter runs/checker/pilot/adapter \
  --statements data/dev/dev_statements.jsonl --transcripts data/dev/dev_transcripts.jsonl \
  --out runs/dev/checker_pilot.jsonl
.venv/bin/python -m notecheck.dev_eval --scores runs/dev/checker_pilot.jsonl --scores results/dev/minicheck_dev.jsonl
```

Pilot prompts are 1,641 tokens at the median and 3,726 at most (Qwen3 tokenizer), about
5.8M tokens per epoch, so a full epoch needs an A100-class GPU; a T4 is enough for the debug run.
