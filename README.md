# Clinical note checker

Code and data for *Counterfactual Training for Small Clinical Note Checkers* (Generative AI
Engineering course project).

**Trained adapters (Hugging Face):** https://huggingface.co/clinical-note-checker-team/clinical-note-checker-adapters

A checker reads one sentence of a clinical note plus the full doctor-patient transcript and
returns one score; higher means more likely wrong. We fine-tune Qwen3-8B with QLoRA on
counterfactual data: transcripts edited so that a note sentence becomes unsupported, plus
neutral edits (paraphrases that keep every fact) that leave it supported. The checker is
compared with Claude Sonnet 5.5, MiniCheck-7B, AlignScore-large, untrained Qwen3-8B and a
word-overlap floor on three frozen test sets.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

The tests need nothing else. `scripts/fetch_data.sh` clones the three public sources into
`data/raw/` (git-ignored); it is needed only to rebuild the test sets or to build new training
data. `python -m notecheck.freeze` (without `--write`) then checks a rebuild against the manifest.

Extra packages per system, installed only where that system runs:

| System | Packages |
|---|---|
| Claude | `anthropic` (set your own API key in the environment) |
| Qwen3-8B, prompted or trained | `torch transformers accelerate bitsandbytes peft` |
| MiniCheck-7B | `minicheck[llm]`, NLTK `punkt_tab` |
| AlignScore-large | AlignScore from its repository with `pip install --no-deps`, plus `pytorch-lightning scikit-learn nltk`, NLTK `punkt_tab` and the checkpoint `AlignScore-large.ckpt` (Hugging Face `yzha/AlignScore`) |

## Demo

**Open the demo:** https://sumisha4.github.io/clinical-note-checker/demo/note_checker_demo.html

`demo/note_checker_demo.html` is one file that also runs offline: download it and open it in a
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

## Test sets and development set

All are frozen; do not rebuild or edit them. For E1, E2 and E3, `MANIFEST.json` in
`data/eval/` and `data/e3/` holds the file hashes, and the scorers refuse a file that differs.
The committed `data/dev/` is the development set of record.

| Set | Source | Size | Scored as |
|---|---|---|---|
| E1 (`data/eval/`) | ACI-Bench expert annotations | 54 visits, 2,072 sentences, 61 high-severity targets | Recall of targets with the top 10% of sentences reviewed |
| E2 (`data/eval/`) | PriMock57 clinician evaluation | 57 visits, 4,922 sentences, 629 critical targets (ceiling 78.2%) | Same |
| E3 (`data/e3/`) | Notes written by Claude Sonnet 5.5, Qwen3-8B and Gemma-3-27B for the 111 E1 and E2 transcripts, with planted errors | 4,497 sentences, 1,507 planted errors, 2,990 controls | Errors detected with at most 5% of controls flagged |
| Development (`data/dev/`) | 20 ACI-Bench visits with planted errors | 354 sentences, 119 errors, 235 controls | Same as E3 |

Planted error types: wrong value, negation, attribution (fact moved to another person) and not
mentioned. The answer-key rules and counts are in `docs/answer_keys.md`; the ACI-Bench split
(54 test, 20 development, 133 training-pool visits) is `data/eval/aci_splits.json`.

## Protocol

- Each test set is run once per system. Develop and tune on `data/dev/` only.
  `baselines/run.py --test-set` refuses to overwrite an existing result.
- Prompts, code and training data are committed before any test run that uses them.
- Training uses only the 133-visit training pool (plus MTS-Dialog, MedSynth and, for
  experiment 1, ANLI); never E1, E2 or the development visits.
- Every reported number comes from a file under `results/`.
- Hosts that cannot see this repository (Kaggle, Colab) get a bundle with no answer key:
  `python -m notecheck.test_bundle pack`, described in `cluster/TEST_RUNS.md`.

## Scoring a system

A system writes one JSON line per statement, `{"id": ..., "score": ...}`, higher meaning more
likely wrong, every statement scored exactly once.

```bash
# development set (safe to rerun)
.venv/bin/python -m notecheck.baselines.run --system qwen --prompt v1 \
  --statements data/dev/dev_statements.jsonl --transcripts data/dev/dev_transcripts.jsonl \
  --out runs/dev/qwen_v1.jsonl
.venv/bin/python -m notecheck.dev_eval --scores runs/dev/qwen_v1.jsonl

# test sets (once per system)
.venv/bin/python -m notecheck.baselines.run --system minicheck --test-set e1 --out results/test/minicheck_e1.jsonl
.venv/bin/python -m notecheck.evaluate --set e1 --scores results/test/checker_cf_full_e1.jsonl --versus results/test/minicheck_e1.jsonl
.venv/bin/python -m notecheck.evaluate_e3 --scores results/test/checker_cf_full_e3.jsonl --versus results/test/minicheck_e3.jsonl

# every system on E1, E2 and E3, with the H1 and H2 decisions and Holm-corrected comparisons
.venv/bin/python -m notecheck.final_scores --ours checker_cf_full --out results/test/final_scores_cf_full.json
```

`--system` is one of `claude`, `qwen`, `minicheck`, `alignscore`, `lexical` or `checker`
(with `--adapter DIR`). Prompted systems use the prompt pinned in `FINAL_PROMPTS`
(`notecheck/baselines/run.py`): v2 for Claude, v1 for Qwen3-8B; candidates are in
`notecheck/baselines/prompts.py`.

## Training data

| Files in `data/train/` | Contents |
|---|---|
| `cf_full_*` | The counterfactual set of record: 46,192 statements (10,550 errors from edits, 5,272 neutral edits, 30,370 controls) from ACI-Bench training visits, MTS-Dialog and MedSynth |
| `cf_aci_*` | The same method on the ACI-Bench training pool only |
| `anli_*`, `anli_matched_*` | ANLI R1 to R3 as checker data; `anli_matched` is a random sample the size of `cf_full` (seed 0) |
| `pilot_*` | Early template edits used to debug training |

Each set has a `*_counts.json`. The variants without neutral edits (`*_noneutral`, the same
statements with the neutral-edit rows removed, as in `cluster/burst/train_exp2.sbatch`) and the
mixed `cf_full_anli` set are not committed; the run configs in `results/dev/` identify each by
SHA-256.

The generator (`notecheck/counterfactual.py`, sources in `notecheck/train_sources.py`) asks
Llama-3.3-70B-Instruct to rewrite the transcript turn that supports a sentence, then rule
checks keep only edits that changed the intended thing (and, for neutral edits, changed
nothing). It ran on the HPC cluster (`cluster/burst/generate_cf.sbatch`).

```bash
.venv/bin/python -m notecheck.counterfactual --dry-run --limit-visits 2   # prompts and counts, no model
.venv/bin/python -m notecheck.counterfactual --model meta-llama/Llama-3.3-70B-Instruct --cache runs/cf/cache.jsonl
.venv/bin/python -m notecheck.checker.anli --match data/train/cf_full --seed 0
```

## Trained checker (QLoRA on Qwen3-8B)

`notecheck/checker/` fine-tunes Qwen3-8B with LoRA on a 4-bit base. The model sees the same
system prompt and numbered transcript as the prompted baselines and answers "Yes" (supported)
or "No"; the score is P(No) from one forward pass. Every variant uses the same settings: one
epoch, batch 1 with 16 accumulation steps, learning rate 1e-4, LoRA rank 16. Ten percent of the
training visits are held out for validation; the development set is never read in training.
`checker.data.load` refuses any visit outside the training pool.

```bash
.venv/bin/python -m notecheck.checker.train --statements data/train/cf_full_statements.jsonl \
  --transcripts data/train/cf_full_transcripts.jsonl --out runs/checker/cf_full
.venv/bin/python -m notecheck.baselines.run --system checker --adapter runs/checker/cf_full/adapter \
  --statements data/dev/dev_statements.jsonl --transcripts data/dev/dev_transcripts.jsonl \
  --out runs/dev/checker_cf_full.jsonl
```

A full epoch on `cf_full` needs an A100-class GPU; a T4 is enough for a debug run
(`--max-steps 20 --limit 64`). The trained adapters are on Hugging Face; `results/checkpoints.json`
gives each one's repository, commit and SHA-256. **Our checker is `cf_full`**; every other
trained variant is an experiment.

## Results

Recall of target errors with the top 10% of sentences reviewed (E1, E2), and planted errors
detected with at most 5% of controls flagged (E3); 95% paired-bootstrap intervals over visits.
Source: `results/test/final_scores_cf_full.json`.

| System | E1 | E2 | E3 |
|---|---|---|---|
| **Ours (`cf_full`)** | 29.0% (14.9 to 41.5) | 35.3% (31.0 to 39.8) | 69.6% (64.9 to 73.9) |
| Claude Sonnet 5.5, prompt v2 | 45.9% (33.3 to 62.7) | 53.8% (49.8 to 58.2) | 67.1% (63.1 to 70.5) |
| MiniCheck-7B | 47.5% (34.4 to 58.3) | 39.1% (35.0 to 43.2) | 53.9% (48.2 to 59.8) |
| Qwen3-8B prompt v1 (untrained) | 22.5% (11.9 to 33.1) | 45.4% (41.1 to 49.3) | 23.9% (21.3 to 28.5) |
| AlignScore-large | 14.8% (5.3 to 24.2) | 26.4% (22.9 to 29.9) | 12.9% (8.7 to 17.4) |
| Word overlap | 12.0% (4.4 to 20.7) | 15.4% (12.5 to 18.4) | 14.1% (12.5 to 21.3) |

- **H1** (beat MiniCheck on E1 and E2): not supported. Differences −18.5 (−30.8 to −6.8) and
  −3.8 (−8.5 to +0.4).
- **H2** (within 5 points of Claude on E1 and E2): not supported. Differences −16.9 (−33.4 to −6.1)
  and −18.5 (−23.0 to −14.4).
- On E3 our checker is level with Claude and finds 214 of 216 attribution errors, but only 150 of
  441 negation errors.

Experiments (all in `results/test/`):

| Experiment | Files | Code |
|---|---|---|
| 1. Training data: counterfactual vs size-matched ANLI vs both | `cf_full_vs_anli_matched_e*.json`, `cf_full_anli_vs_*_e*.json` | `notecheck/checker/anli.py` |
| 2. With vs without neutral edits | `cf_full_vs_cf_full_noneutral_e*.json` | `notecheck/checker/train.py` |
| 3. Shortcut probe (evidence removed or paraphrased) | `results/probe/probe_report.json`; data in `data/probe/` | `notecheck/probe.py`, `probe_eval.py` |
| Error analysis by error type | `error_analysis_e*.json`, `error_analysis_checker.json` | `notecheck/error_analysis.py`, `error_analysis_checker.py` |
| Post hoc (decided after all scores were in) | `posthoc.json`, `edge_cases.json` | `notecheck/posthoc.py`, `edge_cases.py` |

Development-set scores, run configs and reports are in `results/dev/`.

## Layout

| Path | Contents |
|---|---|
| `notecheck/transcripts.py` | `render()` gives the numbered transcript text every system receives |
| `notecheck/build_e1.py`, `build_e2.py`, `build_e3.py`, `write_notes.py`, `devset.py`, `freeze.py` | Test-set and development-set builders (sets are frozen; do not rerun with `--write`) |
| `notecheck/metrics.py`, `stats.py` | Review-budget recall, recall curve, PR area; paired bootstrap over visits, H1/H2, Holm |
| `notecheck/evaluate.py`, `evaluate_e3.py`, `dev_eval.py`, `final_scores.py` | Scoring on E1/E2, E3, the development set, and all systems together |
| `notecheck/baselines/` | One runner for every compared system (`run.py`), prompts in `prompts.py` |
| `notecheck/counterfactual.py`, `train_sources.py` | Counterfactual generator with neutral edits |
| `notecheck/checker/` | QLoRA training (`train.py`), scoring (`score.py`), data loading, ANLI data |
| `notecheck/probe.py`, `probe_eval.py` | Shortcut probe (experiment 3) |
| `notecheck/error_analysis*.py`, `posthoc.py`, `edge_cases.py` | Failure analysis |
| `notecheck/test_bundle.py` | Test inputs without answer keys for outside hosts |
| `cluster/` | HPC (`burst/`), Kaggle and Colab job scripts and instructions |
| `demo/` | Offline demo page |
| `results/test/`, `results/dev/`, `results/probe/` | Score files and reports of record |
| `runs/` | Scratch output, git-ignored |

The repository is private: it contains test sets with labels. Never commit API keys or tokens.
