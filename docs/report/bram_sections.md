# Report sections: counterfactual data, E3 notes, baseline runs, shortcut probe (draft, Bram)

Draft for the final report. Every number cites the file it comes from (CLAUDE.md rule 4).
Items marked **[pending]** wait on runs that have not happened yet. Section numbers are
placeholders; renumber to fit the report.

---

## X.1 Counterfactual training data

A checker trained only on naturally occurring errors sees few of the errors we care most about,
and no pairs that differ in a single fact. We therefore build training pairs by editing the
transcript rather than the note: the note sentence keeps its wording, and one transcript turn
is rewritten so that the sentence becomes unsupported. Because only the evidence changes, the
label is exact by construction.

**Choosing what to edit.** A note sentence is used only if at least two of its content words
occur in exactly one turn of the transcript. That turn then carries the fact, so editing it
changes what the transcript supports. This is the same strict check used to build E3. The
development set's attribution template lacked it, and many of its planted attribution errors
turned out to be supported by another turn (Section [known limitations]).

**Edit types.** A rewriting model (Llama-3.3-70B-Instruct, used for nothing else in the project,
so no compared system shapes the training data) rewrites the carrying turn in one of five ways.
Each rewrite must pass fixed rule checks before it is kept:

| Type | Instruction to the rewriter | Rule check on the rewrite |
|---|---|---|
| Wrong value | change the number the sentence relies on | a number of the sentence is gone from the turn, and a new number appears |
| Negation | state the opposite | the turn's negation words changed; most of the fact's words remain |
| Attribution | make the fact about another person | a new person word appears; most of the fact's words remain |
| Not mentioned | remove the fact | none of the fact's turn-unique words remain |
| Neutral | paraphrase, keeping every fact | same numbers, same negation words, same people; at least two thirds of the fact's words kept |

The first attempt is greedy; a failed rewrite is retried with sampling (temperature 0.7, top-p
0.95), up to three attempts. Replies that reach the token limit are rejected, so no training
turn stops partway through.

**Neutral edits.** Neutral edits paraphrase a supporting turn without changing its facts. Without
them, every edited turn in the training data would accompany an error, and a checker could learn
"an edited-looking turn means an error" instead of comparing the sentence with the evidence.
Experiment 2 trains with and without them.

**Controls.** Each edit also contributes up to two control sentences from the same note that
share no content word with the edited turn, and so remain supported.

**Sources and size.** Training visits come from the 133-visit ACI-Bench training pool, MTS-Dialog
and MedSynth. Near-duplicates of E1, E2 and development transcripts are removed, and no E1, E2 or
development visit is used. The full set (`data/train/cf_full_counts.json`):

| | Count |
|---|---|
| Visits (ACI-Bench / MTS-Dialog / MedSynth) | 3,829 (133 / 1,696 / 2,000) |
| Statements | 46,192 |
| Errors: wrong value / negation / attribution / not mentioned | 2,100 / 3,845 / 2,624 / 1,981 (10,550) |
| Neutral edits (supported) | 5,272 |
| Controls (supported) | 30,370 |

The rule checks reject many rewrites, most of them neutral ones: 5,272 of 11,772 attempted
neutral edits were kept. The most common rejection reasons were "fact words lost" (10,532
rejected attempts) and "negation changed" (7,915). The negation check counts *yes* and *yeah*
as well as *no*, and a paraphrase of a long spoken turn tends to drop some of them. We kept the
check strict rather than admit paraphrases that might flip a yes/no answer.

---

## X.2 Model-written notes for E3

E3 tests the checkers on notes written by current models rather than by humans. Three models each
wrote one note for each of the 111 transcripts of E1 and E2, with the same fixed prompt
(`notecheck/write_notes.py`): Claude Sonnet 5.5, Qwen3-8B and Gemma-3-27B-it. Both open models ran
in 4-bit: Qwen3-8B in float16 on a Kaggle T4, and Gemma 3 in bfloat16 on a Colab L4, since its
activations overflow in float16. Writing notes involves no labels, so it is not a test run.

Errors were then planted in these 333 notes with the development-set templates and the strict
evidence check. Counts (`data/e3/e3_counts.json`):

| Note writer | Sentences | Planted errors |
|---|---|---|
| Claude Sonnet 5.5 | 5,342 | 557 |
| Qwen3-8B | 2,521 | 467 |
| Gemma-3-27B-it | 3,103 | 483 |
| All | | 1,507 errors, 2,990 controls, 4,497 statements |

---

## X.3 AlignScore baseline

AlignScore-large (Zha et al., 2023) is a RoBERTa-large alignment model trained on many NLI-style
tasks. It serves as the non-LLM factual-consistency baseline. It splits the transcript into
chunks and the sentence into parts, and scores each part by its best-aligned chunk. Its released
code pins old library versions; we load the released checkpoint on current versions and use its
unchanged scoring code (`notecheck/baselines/factcheckers.py`). We checked it on simple pairs,
and the Apple GPU and CPU outputs agree.

**Development set** (`results/dev/alignscore_dev_report.json`): 17 of 119 planted errors detected
with 4.7% of controls flagged (attribution 2 of 22, negation 2 of 12, wrong value 4 of 25, not
mentioned 9 of 60), PR area 0.48. For comparison, MiniCheck-7B detects 65 of 119 (PR area 0.73,
`results/dev/minicheck_dev_report.json`). To flag no more than 5% of controls, the threshold has
to sit at 0.93. AlignScore rates many correct sentences as unsupported, mostly sentences that
summarise what was said across several turns of the dialogue.

**Test sets**, each run once (recall of target errors with the top 10% of sentences reviewed, 95%
bootstrap interval over visits; `results/test/alignscore_e{1,2,3}_report.json`):

| Set | AlignScore | MiniCheck-7B | Difference (AlignScore − MiniCheck) |
|---|---|---|---|
| E1 | 14.8% (5.3 to 24.2) | 47.5% | −32.8 points (−45.2 to −18.2) |
| E2 | 26.4% (22.9 to 29.9) | 39.1% | −12.7 points (−17.2 to −8.5) |
| E3 | 16.9% (15.1 to 19.0); ceiling 29.8% | 28.7% (28.0 to 29.2) | |

On E3, with no more than 5% of controls flagged, AlignScore detects 12.9% of the planted errors
(8.7 to 17.4): attribution 18 of 216, negation 17 of 441, wrong value 41 of 190, not mentioned
118 of 660. By note writer, it detects 70 of 557 errors in Claude's notes, 53 of 467 in Qwen's
and 71 of 483 in Gemma's.

AlignScore is therefore well below MiniCheck on both human-annotated test sets. Sentence-level
NLI models trained on short premises do not carry over to long, informal doctor-patient dialogue,
where the evidence for one note sentence is often spread over several turns. This supports
comparing against a dialogue-capable 7B checker (MiniCheck) rather than a classical NLI one.

---

## X.4 Prompted Qwen3-8B and MiniCheck on E3

**Prompted Qwen3-8B** is the untrained base model of our checker, given the same task as a
prompt (prompt v1, chosen on the development set; five sampled ratings at temperature 0.7,
averaged). It shows how much of the checker's performance the base model already has. On the
development set it detects 42 of 119 planted errors (`results/dev/dev_report.json`). On the test
sets, each run once (`results/test/qwen_e{1,2,3}_report.json`):

| Set | Qwen3-8B v1 | MiniCheck-7B | Difference (Qwen − MiniCheck) |
|---|---|---|---|
| E1 | 22.5% (11.9 to 33.1) | 47.5% | −25.0 points (−35.6 to −12.1) |
| E2 | 45.4% (41.1 to 49.3) | 39.1% | +6.3 points (1.8 to 10.4) |
| E3 | 22.8% (21.1 to 24.3); ceiling 29.8% | 28.7% | |

On E3, with no more than 5% of controls flagged, it detects 23.9% of the planted errors (21.3
to 28.5; `results/test/qwen_e3_report.json`): attribution 29 of 216, negation 89 of 441, wrong
value 56 of 190, not mentioned 186 of 660.

The untrained model is already above MiniCheck on E2 but far below it on E1 and E3. Its scores are coarse: 1,934 of 2,072 E1 scores and 4,346 of
4,922 E2 scores are exactly 0. The recall metric resolves tied scores in expectation, so a model
that outputs few distinct scores gets no ordering for free.

**MiniCheck-7B on E3** (`results/test/minicheck_e3_report.json`). With no more than 5% of controls
flagged, MiniCheck detects 53.9% of the 1,507 planted errors (48.2 to 59.8), against 67.1% for
Claude Sonnet 5.5 (`results/test/claude_e3_report.json`). The gap is mostly attribution:

| Error type | MiniCheck-7B | Claude Sonnet 5.5 | AlignScore | Word overlap |
|---|---|---|---|---|
| Attribution (216) | 25 | 97 | 18 | 0 |
| Negation (441) | 155 | 193 | 17 | 3 |
| Wrong value (190) | 143 | 168 | 41 | 1 |
| Not mentioned (660) | 490 | 553 | 118 | 208 |
| All (1,507) | 813 (53.9%) | 1,011 (67.1%) | 194 (12.9%) | 212 (14.1%) |

MiniCheck finds missing facts and changed values but rarely notices a fact moved to another
person: 12% of attribution errors, against 45% for Claude. This repeats the development-set
pattern on notes from three different models. It is the error that counterfactual attribution
edits are designed to teach. On E3, recall at 10% reviewed is near its ceiling of 29.8% for
both MiniCheck (28.7%) and Claude (28.5%), so detection with at most 5% of controls flagged is the
measure that separates systems there.

**How the runs were made.** Kaggle and Colab GPUs cannot see the private repository, so the test
sets were sent to them without answer keys: ids were replaced by random codes and rows shuffled
(`notecheck/test_bundle.py`), and the key stayed local. Each score file was mapped back to the real
ids after the run, which checks that every statement was scored exactly once. Qwen on E1 ran on a
Kaggle T4, which stopped at its 12-hour limit after 2,019 statements. A second session finished
the other 53 from the partial file, whose lines it left unchanged. Qwen on E2 and E3, and
MiniCheck on E3, ran on a Colab L4. The Qwen E3 run was written by mistake into the E2 run's output
file (the output path was left unchanged and the run resumed). The first 4,922 lines of that file
are identical to the committed E2 score file and the remaining 4,497 are exactly the E3 statements,
so the two were separated without loss and no statement was scored twice. The runner now refuses
to resume into a file that holds another set's statements.

## X.5 Experiment 3: shortcut probe

**Question.** Does a checker judge a sentence by reading the transcript, or by surface cues? Two
cues are plausible. A checker might rate a sentence by its wording alone, without reading the
transcript. Or a checker trained on counterfactual edits might learn that an edited-looking turn
signals an error.

**Design** (`notecheck/probe.py`). The probe draws on the 20 development visits only, using their
original reference notes and unedited transcripts; no test or training visit is used. We take
every reference-note sentence that a single turn carries, by the same strict check as above:
280 sentences. Generic sentences such as "the patient agrees with the plan" are left out. Each
sentence appears in three paired conditions:

| Condition | Transcript | Label | A checker that uses the shortcut… |
|---|---|---|---|
| Original | the visit's own | supported | (baseline) |
| Swap | the next development visit's | error | …that ignores the transcript fails to flag it |
| Neutral | own, with the carrying turn paraphrased | supported | …that learned "edited turn = error" flags it |

Neutral paraphrases use the generator's own model, prompt and rule checks, so a probe edit looks
like a training edit. Because the probe is small, it allows up to eight rewrite attempts instead
of three; the check itself is unchanged. A sentence with no accepted paraphrase is dropped from
all three conditions, so the conditions stay paired. Only 99 of the 280 sentences received an
accepted paraphrase, so the probe has 297 statements (`data/probe/probe_counts.json`). Most failed
rewrites were rejected because a yes or no changed (841 rejected attempts), or because numbers
changed (360) or fact words were lost (344).

**Measures** (`notecheck/probe_eval.py`). The flagging threshold is set on the development set at
5% of controls flagged, as elsewhere. We report the share of sentences flagged in each condition,
the share where the swap scores above the original, and the neutral *excess*: neutral minus
original flag rate, which is the shortcut. Intervals are bootstrapped over visits. A second,
data-free probe splits the development set at its median word overlap with the transcript and
compares detection in the high- and low-overlap halves. A checker that relies on word overlap
detects errors mainly when overlap is low.

**Prediction, stated before scoring.** The checker trained without neutral edits shows a larger
neutral excess than the one trained with them.

**Results** (`results/probe/probe_report.json`; 99 sentences from 18 of the 20 development visits,
95% intervals over visits). Rates are percentages of the 99 sentences, at each system's development
threshold (at most 5% of development controls flagged).

| System | Original flagged | Swap flagged | Swap higher | Neutral flagged | Neutral excess | Neutral higher |
|---|---|---|---|---|---|---|
| cf_full (ours) | 1.0 (0.0 to 3.4) | 77.8 (63.6 to 89.8) | 98.0 (95.3 to 100.0) | 0.0 (0.0 to 0.0) | -1.0 (-3.4 to 0.0) | 62.1 (50.0 to 72.9) |
| cf_full, no neutral edits | 1.0 (0.0 to 3.0) | 85.9 (72.1 to 95.6) | 98.0 (95.8 to 100.0) | 1.0 (0.0 to 3.0) | 0.0 (0.0 to 0.0) | 76.8 (68.9 to 84.3) |
| ANLI only (size-matched) | 5.1 (0.0 to 9.5) | 96.0 (91.3 to 100.0) | 99.0 (97.1 to 100.0) | 3.0 (0.0 to 6.3) | -2.0 (-6.3 to 2.5) | 42.4 (29.8 to 56.0) |
| Claude Sonnet 5.5, prompt v2 | 2.0 (0.0 to 4.6) | 99.0 (97.1 to 100.0) | 99.0 (97.1 to 100.0) | 4.0 (1.1 to 6.9) | 2.0 (0.0 to 4.7) | 61.6 (54.3 to 69.4) |
| Qwen3-8B, prompt v1 | 3.0 (0.0 to 6.5) | 71.7 (63.7 to 80.4) | 84.8 (81.0 to 89.0) | 3.0 (0.0 to 6.2) | 0.0 (-2.9 to 2.7) | 49.0 (46.6 to 51.5) |
| MiniCheck-7B | 3.0 (0.0 to 5.7) | 98.0 (95.8 to 100.0) | 99.0 (97.1 to 100.0) | 5.1 (1.1 to 9.2) | 2.0 (0.0 to 5.0) | 46.5 (34.4 to 61.7) |
| AlignScore-large | 1.0 (0.0 to 3.7) | 17.2 (10.0 to 25.9) | 87.9 (78.2 to 93.9) | 2.0 (0.0 to 5.5) | 1.0 (0.0 to 3.6) | 50.0 (40.1 to 63.0) |
| Word overlap | 0.0 (0.0 to 0.0) | 44.4 (36.6 to 52.7) | 99.0 (97.1 to 100.0) | 0.0 (0.0 to 0.0) | 0.0 (0.0 to 0.0) | 59.6 (50.5 to 68.4) |

*Swap higher* and *neutral higher* are the share of sentences whose score rises under the change
(ties count half), so 50% means the change does not move the score. They need no threshold.

Development set split at median word overlap (errors detected; controls flagged):

| System | Errors, high overlap (54) | Errors, low overlap (65) | Controls, high overlap (129) | Controls, low overlap (106) |
|---|---|---|---|---|
| cf_full (ours) | 34 | 42 | 3 | 6 |
| cf_full, no neutral edits | 40 | 48 | 4 | 7 |
| ANLI only (size-matched) | 22 | 40 | 2 | 9 |
| Claude Sonnet 5.5, prompt v2 | 25 | 50 | 3 | 8 |
| Qwen3-8B, prompt v1 | 14 | 28 | 5 | 6 |
| MiniCheck-7B | 22 | 43 | 0 | 11 |
| AlignScore-large | 6 | 11 | 6 | 5 |
| Word overlap | 0 | 10 | 0 | 11 |

**Reading.** All values are from `results/probe/probe_report.json`. With 99 sentences from 18
visits the intervals are wide, so differences of a few points are not distinguishable.

- *Neutral edits (the prediction).* At the development threshold, paraphrasing the carrying turn
  causes no extra flags for either trained checker (neutral excess -1.0 with neutral edits, 0.0
  without). The threshold-free measure moves in the predicted direction. Without neutral edits the
  checker's score rises after a paraphrase for 76.8% of sentences (68.9 to 84.3); with them, 62.1%
  (50.0 to 72.9). The separate intervals overlap, but the two checkers were scored on the same sentences, so the
  paired difference is the right test. Computed after the results were seen (post hoc,
  `results/test/posthoc.json`), it is 14.6 points (5.9 to 25.0, bootstrap over the 18 visits). Neutral edits appear to
  reduce how much an edited-looking turn raises the score. At the operating threshold neither checker
  turns that into false flags.
- *Using the transcript.* Every system's score rises when the evidence is swapped out for most
  sentences (swap higher 84.8% to 99.0%), so none ignores the transcript. At the operating
  threshold, MiniCheck, Claude and the ANLI-only checker flag 96% to 99% of swapped sentences. The
  counterfactual checkers flag fewer: 77.8% with neutral edits and 85.9% without. Prompted Qwen3-8B
  flags 71.7%, AlignScore 17.2% and word overlap 44.4%, likely because another visit's transcript
  still shares much of a clinical sentence's vocabulary.
- *Word overlap.* The counterfactual checkers detect more development errors that reuse the
  transcript's words (34 and 40 of 54 high-overlap errors) than Claude (25), MiniCheck (22) or the
  ANLI-only checker (22). Word overlap itself detects none of them. Counterfactual training
  therefore does not lean on word overlap. The development errors are planted edits of the same four kinds
  that counterfactual training uses, though, so this comparison may flatter it.

---

## X.6 Limitations these sections raise

- **Rule checks are lexical.** They confirm that numbers, negation words and person words changed
  as required, but they cannot confirm that the meaning changed. A negation edit that adds "no"
  in an unrelated clause would pass.
- **The neutral-edit rejection rate is high** (5,272 of 11,772 kept), so neutral edits come mostly
  from turns that are easy to paraphrase. This may bias them towards shorter or simpler turns.
- **The probe keeps only 99 of 280 sentences**, those whose carrying turn could be paraphrased
  under the rule checks. The dropped sentences may come from longer or harder turns, so the
  neutral condition may understate the shortcut on such turns.
- **Probe sentences come from the development visits**, which were also used to tune checkers. The
  probe measures behaviour, not test performance, but it is not fully independent of tuning.
- **Qwen ran on two GPU types** (T4 for E1, L4 for E2 and E3). The model, 4-bit loading, precision,
  prompt and sampling are the same; sampled ratings are not deterministic on any hardware.
- **Swap partners are fixed** (the next visit in sorted order), so some swapped transcripts may
  still support a generic sentence. The strict carrying check limits this but cannot rule it out.
