# Clinical note checker: team context

Read this first. It tells a new session what the project is, what is done, what must not be
touched, and who owns what. Status as of 26 November 2026. Deadline 3 December 2026.

## Project

*Counterfactual Training for Small Clinical Note Checkers* (Generative AI Engineering course
project). Team: Sumisha Mohan, Bram Simonnet, Aryan Yadav.

A checker reads one sentence of a clinical note plus the full doctor-patient transcript and
returns one score; higher means more likely wrong. We fine-tune Qwen3-8B (QLoRA) on
counterfactual data: transcripts edited so that a note sentence becomes unsupported, plus
neutral edits that leave it supported.

Hypotheses, both on recall of serious errors when the top 10% of sentences is reviewed:

- **H1**: our checker beats Bespoke-MiniCheck-7B on E1 and E2 (paired-difference interval above 0).
- **H2**: it is within 5 points of Claude Sonnet 5.5 on both (interval lower bound above -5).

## Rules that must not be broken

1. **Each test set (E1, E2, later E3) is run once per system.** Never run a system on a test set
   while developing it. Develop on `data/dev/` only. `baselines/run.py --test-set` refuses to
   overwrite an existing result.
2. **Do not rebuild or edit `data/eval/` or `data/dev/`.** The answer keys were frozen on
   9 November; `MANIFEST.json` holds their hashes and `evaluate.py` refuses a file that differs.
   Never run `python -m notecheck.freeze --write`. The committed `data/dev/` is the set of record.
3. **Commit prompts, code and training data before any test run** that uses them.
4. **Every number in a report must come from a file under `results/`.** Label estimates as estimates.
5. **Keep the GitHub repository private.** It contains test sets with labels.
6. **No training on E1, E2 or the 20 development visits.** Training uses the 133-visit pool in
   `data/eval/aci_splits.json`.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

The tests need nothing else. `scripts/fetch_data.sh` clones the three public sources into
`data/raw/` (git-ignored); it is needed only to rebuild the test sets or to build new data from
the training pool, and `python -m notecheck.freeze` (no `--write`) then checks a rebuild against
the manifest.

Extra packages per system, installed only where that system runs: `anthropic` (Claude),
`transformers accelerate bitsandbytes` (Qwen3-8B), `minicheck[llm]` plus NLTK `punkt_tab`
(MiniCheck), AlignScore installed with `pip install --no-deps` from its repository plus
`pytorch-lightning scikit-learn nltk` (NLTK `punkt_tab`) and its checkpoint `AlignScore-large.ckpt`
(Hugging Face `yzha/AlignScore`); `AlignScoreScorer` loads it on current torch and transformers.

## Layout

| Path | Contents |
|---|---|
| `docs/answer_keys.md` | Frozen answer-key rules and counts |
| `data/eval/` | E1 and E2 statements and transcripts, splits, manifest. Frozen |
| `data/dev/` | Development set: 354 sentences from 20 visits, 119 planted errors, 235 controls. Frozen |
| `data/train/pilot_*` | Pilot training data from the 133 training visits: 1,078 template edits, 2,156 controls |
| `notecheck/transcripts.py` | `render()` gives the numbered transcript text every system receives |
| `notecheck/metrics.py`, `stats.py` | Review-budget recall, recall curve, PR area; paired bootstrap over visits, H1/H2, Holm |
| `notecheck/evaluate.py`, `evaluate_e3.py` | Scores a system on E1 or E2; on E3 |
| `notecheck/final_scores.py` | Every system on E1, E2 and E3; H1, H2 and Holm in one report |
| `notecheck/devset.py`, `dev_eval.py` | Planted-error templates; development-set scoring |
| `notecheck/write_notes.py`, `build_e3.py` | Model-written notes for E3; the E3 builder |
| `notecheck/baselines/` | One runner for every compared system (`run.py`), prompts in `prompts.py` |
| `results/test/`, `results/dev/` | Score files and reports of record |
| `runs/` | Scratch output, git-ignored |

## Interface every system must follow

Input: one statement and its transcript rendered by `notecheck.transcripts.render()`.
Output: one JSON line per statement, `{"id": ..., "score": ...}`, higher means more likely
wrong, every statement of the set scored exactly once.

```bash
# development set (safe to rerun)
.venv/bin/python -m notecheck.baselines.run --system qwen --prompt v1 \
  --statements data/dev/dev_statements.jsonl --transcripts data/dev/dev_transcripts.jsonl \
  --out runs/dev/qwen_v1.jsonl
.venv/bin/python -m notecheck.dev_eval --scores runs/dev/qwen_v1.jsonl --out runs/dev/report.json

# test set (once per system)
.venv/bin/python -m notecheck.baselines.run --system minicheck --test-set e1 --out results/test/minicheck_e1.jsonl
.venv/bin/python -m notecheck.evaluate --set e1 --scores results/test/ours_e1.jsonl --versus results/test/minicheck_e1.jsonl
```

`--system` is one of `claude`, `qwen`, `minicheck`, `alignscore`, `lexical`. A trained checker
does not need the runner; it only has to write the score file in the format above.

## Data

- **E1**: ACI-Bench expert annotations. 54 visits, 2,072 note sentences, 171 errors,
  61 high-severity targets. Scored per sentence, because the release gives claim text only for
  error claims.
- **E2**: PriMock57 clinician evaluation. 57 visits, 4,922 sentences, 822 errors (marked by at
  least 3 of 5 clinicians), 629 critical targets. Recall at 10% cannot exceed 78.2%.
- **E3**: built and frozen 25 November (`data/e3/`, hashes in `data/e3/MANIFEST.json`; `build_e3`
  refuses to rebuild it in place). Claude Sonnet 5.5, Qwen3-8B and Gemma-3-27B each wrote a note
  for the 111 transcripts of E1 and E2 (333 notes); the templates of `devset.py` planted errors in
  them. 4,497 statements: 1,507 planted errors (Claude notes 557, Qwen 467, Gemma 483; attribution
  216, negation 441, wrong value 190, not mentioned 660) and 2,990 controls. Scored like the
  development set (`evaluate_e3`): errors detected with at most 5% of controls flagged, intervals
  over the 111 source transcripts. Run with `run.py --test-set e3`.
- **Development set**: four planted-error types (wrong value, negation, attribution, not
  mentioned). Scored as errors detected with at most 5% of controls flagged.

## Results so far

Recall of target errors, top 10% reviewed, 95% bootstrap interval:

| System | E1 | E2 |
|---|---|---|
| Claude Sonnet 5.5, prompt v2 | 45.9% (33.3 to 62.7) | 53.8% (49.8 to 58.2) |
| MiniCheck-7B | 47.5% (34.4 to 58.3) | 39.1% (35.0 to 43.2) |
| Word-overlap floor | 12.0% (4.4 to 20.7) | 15.4% (12.5 to 18.4) |
| AlignScore-large | 14.8% (5.3 to 24.2) | 26.4% (22.9 to 29.9) |
| Qwen3-8B prompt v1 (untrained) | 22.5% (11.9 to 33.1) | 45.4% (41.1 to 49.3) |
| **Ours, `cf_full`** | 29.0% (14.9 to 41.5) | 35.3% (31.0 to 39.8) |

E3 (planted errors in model-written notes, `results/test/claude_e3_report.json`), Claude Sonnet 5.5
prompt v2: 67.1% of 1,507 errors detected with 4.8% of controls flagged (63.1 to 70.5);
attribution 97 of 216, negation 193 of 441, wrong value 168 of 190, not mentioned 553 of 660.
Recall at 10% is 28.5% against a ceiling of 29.8%.
Word overlap on E3 (`results/test/lexical_e3_report.json`): 14.1% (12.5 to 21.3); it finds only
not-mentioned errors (208 of 660), and 0 attribution, 3 negation, 1 wrong value.

**Our checker (`cf_full`) on the test sets** (`results/test/final_scores_cf_full.json`, scored
29 November): E1 29.0% (14.9 to 41.5), E2 35.3% (31.0 to 39.8). **H1 not supported** (against
MiniCheck: E1 -18.5, -30.8 to -6.8; E2 -3.8, -8.5 to +0.4). **H2 not supported** (against Claude:
E1 -16.9, -33.4 to -6.1; E2 -18.5, -23.0 to -14.4). On E3 it detects 69.6% (64.9 to 73.9), level with
Claude (+2.5 points, Holm p 0.45): attribution 214 of 216, negation 150 of 441, wrong value 164 of 190,
not mentioned 521 of 660. Every baseline is in the final table (rerun 30 November). On E3 MiniCheck detects
53.9% (48.2 to 59.8) and untrained Qwen 23.9% (21.3 to 28.5). Untrained Qwen is above our checker on E2
(10.1 points, Holm p 0.002): training lowered E2 recall.
Experiment 2 (`results/test/cf_full_vs_cf_full_noneutral_e*.json`): without neutral edits recall is
higher on E1 (+7.5, -18.3 to 0.0) and E2 (+6.3, 3.8 to 8.8) and level on E3 (-1.9, -4.9 to +0.7).
Experiment 1, ANLI-only half (`results/test/cf_full_vs_anli_matched_e*.json`): `anli_matched` is
level with `cf_full` on E1 (+11.9 for ANLI, -1.9 to +26.6) and E2 (+2.1, -1.9 to +6.4); `cf_full` is
15.3 points ahead on E3 (10.3 to 20.5). Experiment 1, both (`results/test/cf_full_anli_vs_*_e*.json`,
1 December): `cf_full_anli` is 34.8% on E1, 38.8% on E2 and detects 71.0% on E3; against `cf_full` +5.8
(-2.0 to +14.6), +3.5 (0.1 to 7.3) and +1.4 (-1.3 to +4.2); against `anli_matched` -6.2 (-19.6 to +7.4),
+1.4 (-3.3 to +6.1) and +16.7 (12.0 to 21.7). These are experiments: `cf_full` stays our checker for H1 and H2.
Post hoc (decided 30 November after all scores were in; `results/test/posthoc.json`, `notecheck/posthoc.py`):
on the shortcut probe a paraphrase raises `cf_full_noneutral`'s score more often than `cf_full`'s, by
14.6 points (paired, 5.9 to 25.0). On E1, 5 of the 61 targets are patient-introduction openers; they
account for 6.8 of the 18.5-point gap to MiniCheck. Without them as targets the gap is -12.8 (-25.8 to 0.0).

Development set, planted errors detected:

| Error type | Qwen3-8B prompt v1 (untrained) | MiniCheck-7B | AlignScore-large | Word overlap |
|---|---|---|---|---|
| Attribution | 2 of 22 | 3 of 22 | 2 of 22 | 0 of 22 |
| Negation | 5 of 12 | 6 of 12 | 2 of 12 | 0 of 12 |
| Wrong value | 9 of 25 | 15 of 25 | 4 of 25 | 0 of 25 |
| Not mentioned | 26 of 60 | 41 of 60 | 9 of 60 | 10 of 60 |
| All | 42 of 119 | 65 of 119 | 17 of 119 | 10 of 119 |

Claude Sonnet 5.5 (prompt v1, effort high) on the same set: attribution 3 of 22, negation 10 of 12,
wrong value 16 of 25, not mentioned 43 of 60, all 72 of 119. Cost $2.94 for 1,770 requests.
Prompt v2 (evidence turn, then rating): attribution 4, negation 10, wrong value 17, not mentioned 44,
all 75 of 119, about $2.31. **v2 is Claude's final prompt**, pinned in `FINAL_PROMPTS` in
`notecheck/baselines/run.py`; a test run refuses any other prompt. **Qwen3-8B's final prompt is v1**:
v2 rates every sentence 100, so it is dropped rather than fixed. A prompted system with no pinned
prompt cannot run on a test set.

Error analysis (`notecheck/error_analysis.py`, results in `results/test/error_analysis_e*.json`):
on E1 MiniCheck catches more hallucinations than Claude (67.6% against 48.5% of 68), and the two
are level on misunderstandings and inferences. On E2 Claude's lead grows with clinician agreement:
71.8% against 51.8% on the 110 statements all five clinicians marked critical, and about level
(7.9% against 9.6%) on those only one marked. `notecheck/final_scores.py --ours <name>` scores every
system and gives the H1 and H2 decisions once the checker's score files exist.

What this says: MiniCheck finds missing content but not content that is present and distorted
(attribution, negation, inference). That is the gap the counterfactual training targets. The
untrained base model starts 23 errors behind MiniCheck on the development set.

## Known problems

- **Development-set labels are noisy.** Claude Sonnet 5.5 rates 13 of the 22 planted attribution
  errors as supported: the template edited one patient turn but the fact is stated in another.
  It also rates 8 control sentences above 85; the reference note states things the transcript
  does not. The set stays frozen. `build_e3.py` uses a stricter attribution template (the fact
  must occur only in the edited turn); a counterfactual generator needs the same check.
- **Qwen prompt v2 is broken**: it rates every sentence 100. Do not run it in full.
- **Qwen3-8B gives coarse scores**: 290 of 354 development sentences are rated exactly 0, and
  its five sampled ratings are identical for 331 of 354.
- **AlignScore is weak on dialogue**: 17 of 119 on the development set (PR area 0.48, word overlap
  0.42), `results/dev/alignscore_dev_report.json`. The model itself checks out (correct on simple
  pairs; Apple GPU and CPU agree), but it rates 43% of correct sentences as more likely unsupported
  than supported, mostly sentences that summarise what was said across the dialogue, so the 5%
  false-flag threshold sits at 0.93.
- **Claude on E1 is level with MiniCheck**: difference -1.6 points (interval -11.4 to +14.9),
  so on E1 H2 is close to the same bar as H1. On E2 Claude is 14.7 points above MiniCheck
  (interval 11.2 to 18.5), so there H2 is the harder bar. Do not change training or tuning because of a
  test result; tune on the development set only.
- **Not built**: the shortcut probe data (code merged, `notecheck/probe.py`; its Llama-3.3-70B
  rewrites need the HPC job `cluster/burst/probe.sbatch`).
- **Merged, not run**: the counterfactual generator with neutral edits (`notecheck/counterfactual.py`,
  `notecheck/train_sources.py`, `cluster/burst/generate_cf.sbatch`); its data is not generated yet.
  Rewrites that reach the token cap (2,048) are rejected, so no training turn stops halfway.
- **Claude on E3 is run** (27 November, batch mode, 22,485 requests). Qwen3-8B notes have the most
  controls flagged (95 of 917, against 17 of 1,114 for Claude's notes): Qwen's own notes state
  more that the transcript does not support, so E3 controls there are noisier.
  A read of 25 of the 95 (27 November) found most high-scoring ones to be boilerplate the
  transcript never states ("no known allergies", "no changes to her medications", "advised to
  report any changes"): E3 labels every unedited note sentence supported, so these are label
  errors, not checker errors. Report it; any E3 analysis that drops them is post hoc.
  The QLoRA checker is on `aryan/qlora-checker`; trained on the pilot template data it finds 82 of
  119 development errors (optimistic: the development set uses the same templates).
- **GPU notes**: Qwen3-8B runs on a 15 GB T4 in 4-bit, half precision. MiniCheck-7B has run on
  Colab. Colab free sessions die when the tab disconnects; Kaggle "Save & Run All" does not.

## Who does what, in order

Each list is in the order the tasks should be done. "Waits on" names what must exist first.

### Sumisha: evaluation, prompts, analysis

1. Fix or drop Qwen prompt v2 (read its raw replies on three development sentences).
2. Run Claude Sonnet 5.5 on the development set.
3. Select the final prompt for each prompted baseline on the development set and commit them.
4. Write the Claude notes for E3 (`write_notes --model claude`), then build E3 with
   `build_e3` from all three models' notes, commit it and do not rebuild. Waits on Bram's 3.
5. Run Claude Sonnet 5.5 once on E1, E2 and E3. Waits on 3 and 4.
6. Score every system: intervals, H1 and H2 decisions, Holm correction. Waits on Bram's and
   Aryan's score files.
7. Error analysis by error type, then assemble the report and slides.

### Bram: counterfactual data, probe, baseline runs

1. Write the counterfactual generator with neutral edits.
2. Generate the training data from the 133-visit pool into `data/train/` and commit it.
3. Write the Qwen3-8B and Gemma-3-27B notes for E3 (`write_notes --model hf`) and commit them
   under `data/e3/`.
4. Run AlignScore on the development set (its scorer class is untested; expect fixes).
5. Build the shortcut probe.
6. Run AlignScore and prompted Qwen3-8B once on E1, E2 and E3, and MiniCheck once on E3.
   Waits on Sumisha's 3 and 4.
7. Run experiment 3 (shortcut probe) and send the outputs to Sumisha.

### Aryan: fine-tuning and the trained checker

1. Write the QLoRA training script for Qwen3-8B and debug it on `data/train/pilot_*`.
2. Add a scoring script that writes the score file format above; check it on the development set.
3. Train the first checker on Bram's data. Waits on Bram's 2.
4. Train the other two data variants.
5. Tune on the development set only, then commit code, configs and the chosen checkpoints.
6. Run each trained checker once on E1, E2 and E3. Waits on Sumisha's 4.
7. Run experiments 1 and 2 (training data, neutral edits) and send the outputs to Sumisha.

**Experiment 1 design, decided 28 November 2026, before any trained-checker test run.** Neither
the plan nor this file fixed the ANLI sizes, so they are size-matched to keep data type separate
from data size:
- *ANLI only* (`anli_matched`): a random sample of ANLI R1 to R3 training examples (entailment is
  supported; neutral and contradiction are not) with as many statements as the full counterfactual
  set `cf_full` (46,192), seed 0. The full set it samples from is `data/train/anli_*` (162,865 statements,
  facebook/anli revision 8e4813d81f46d313dac7892e1c28076917cfcdf9).
- *Both* (`cf_full_anli`): `cf_full` plus that same sample.
- Both files come from `python -m notecheck.checker.anli --match data/train/cf_full --seed 0` and are
  committed before training, except the mixed file, which is `cf_full_*` followed by `anli_matched_*` and
  is identified by its SHA-256 in the run config. Every variant is trained with the same script and settings as the
  counterfactual checker (one epoch, batch 1 with 16 accumulation steps, lr 1e-4, LoRA r 16), so the
  ANLI-only run takes the same number of steps as `cf_full` and the mixed run twice as many.
- The earlier run on all 162,865 ANLI examples is a development-set data point only. Test runs use
  the matched checkers. Experiment 2 on the test sets compares `cf_full` with `cf_full_noneutral`.

**Our checker for H1 and H2 is `cf_full`** (score files `results/test/checker_cf_full_e*.jsonl`),
decided 29 November 2026, before any metric was computed on a trained checker's test scores. It is
the method the plan proposes (counterfactual data with neutral edits). `cf_full_noneutral` finds more
development errors (88 against 76 of 119), but the development set's planted errors are template
edits, not rewritten turns, so it cannot show the edit shortcut that neutral edits are meant to
remove; it is reported as experiment 2. Every other trained checker is an experiment, not a test of
H1 or H2.

### Schedule to the deadline: 3 December 2026

Done: Sumisha 2 and 5 for E1 and E2 (Claude), the Claude notes for E3, Claude's and Qwen's final
prompts (v2 and v1), E3 built and frozen, E3 in `final_scores`; Bram 1 (generator, PR #3), 3 (Qwen3-8B
and Gemma-3-27B E3 notes, PR #6), 4 (AlignScore on the development set, PR #7) and 5 (probe code,
PR #8), all merged; Aryan 1 and 2 (training and scoring scripts, on his branch). Behind: the
generation job and the first training run on counterfactual data (Aryan, due 24 and 25 November).

| Date | Sumisha | Aryan | Bram |
|---|---|---|---|
| 24 Nov | Qwen prompt v2 log; pin Qwen's final prompt | `prep_cf.sh`; ACI-only generation job | Qwen3-8B E3 notes (Kaggle); Gemma-3-27B E3 notes (HPC) |
| 25 Nov | Check the smoke-run rewrites | All-sources job, sized from the measured speed; train on `cf_aci_*` | AlignScore on the development set |
| 26 to 27 Nov | Build E3, commit it; Claude on E3 | Loader fix for MTS-Dialog and MedSynth rows; train on full data | Shortcut probe |
| 28 to 29 Nov | Report: method and data sections | Variants: with and without neutral edits (exp. 2), ANLI (exp. 1) | Qwen, AlignScore and MiniCheck test runs |
| 30 Nov | Error analysis on E1 and E2 | Freeze checkpoints; each checker once on E1, E2, E3 | Experiment 3 outputs |
| 1 Dec | Score every system: intervals, H1, H2, Holm | Experiment outputs to Sumisha | Report sections |
| 2 Dec | Error analysis, report, slides | Report sections | Report sections |
| 3 Dec | Submit | | |

Cuts, decided now: stretch experiments 4 to 6 are dropped. If the all-sources generation job
would take more than about 12 GPU hours at the speed the smoke run shows, use fewer MedSynth
visits. If behind on 28 November, cut in this order: the per-model breakdown of E3, then the ANLI
data variant (keep with and without neutral edits). Never the baselines or the single frozen test run.

## Working conventions

- Put new score files of record under `results/dev/` or `results/test/` and commit them with the
  report that `dev_eval` or `evaluate` wrote.
- New training data goes under `data/train/` with a counts file, built from the training pool only.
- Work on a branch and open a pull request; do not force-push `main`.
- Never commit API keys or tokens. Each person sets their own key in their own environment.
