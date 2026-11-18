# Answer keys for E1 and E2

Drafted 2026-11-09, before any checker or baseline has been run on either set.
Plan: *Counterfactual Training for Small Clinical Note Checkers*, Milestone 2 (revised), sections 4 and 5.

The plan fixes two rules in words (section 4, "Fixed answer keys"). Turning them into code
needed further choices that the plan does not make. Those are marked **[choice]**; Sumisha
accepted them on 2026-11-09. The keys are frozen: nothing here changes from now on.

Built files: `data/eval/`. Their hashes and all counts are in `data/eval/MANIFEST.json`;
`python -m notecheck.freeze` rebuilds everything from the raw sources and checks it.

## Sources

| Set | Repository | Commit |
|---|---|---|
| E1 labels and notes | amazon-science/acibench-hallucination-annotations | `3ca53be` |
| E1 transcripts, dev and training visits | wyim/aci-bench | `b909b2b` |
| E2 | babylonhealth/primock57 (`human_eval_data/results.csv`, `transcripts/`) | `cd2ac70` |

All three are CC BY 4.0.

## E1: ACI-Bench expert annotations

The release labels 12,631 rows for 54 visits. One row has no label, leaving 12,630 claims with
265 errors (106 hallucination, 87 inference, 72 misunderstanding; severity 87 high, 138 low,
40 not medically relevant). These match the source README and Table 2 of the plan.

- **E1-1 (plan).** A claim labelled hallucination, inference or misunderstanding is an error.
- **E1-2 (plan).** The primary metric counts high-severity errors: severity `High` in the release.
  `Low` and `NMR` errors are errors but not targets.
- **E1-3 (plan + [choice]).** Results are also reported without inference. In that variant,
  statements whose only errors are inferences are left out of the evaluation (48 statements),
  rather than counted as correct.
- **E1-4 [choice]. The scored unit is the note sentence, not the claim.** The release gives the
  claim text only for the 265 error claims; the 12,365 correct claims carry only the sentence
  they came from. A checker therefore cannot be given each claim. Rows are grouped by visit and
  sentence. A sentence is an error if any of its claims is an error and a target if any of its
  error claims is high severity.
- **E1-5 [choice].** The one unlabelled row (D2N045, "No murmurs, gallops or rubs.") is dropped.
- **E1-6 [choice].** Sentences were split from a JSON dump of the note and some carry fragments
  such as `", "Physical_Exam": "`. The fragments are removed; sentences with nothing else left
  are dropped (630 claims, none an error). Other splitter debris ("Ms.", "1.") is kept as
  labelled.

Result:

| | Count |
|---|---|
| Visits | 54 |
| Statements (sentences) | 2,072 |
| Error statements | 171 (8.3%) |
| Target statements (high severity) | 61 (2.9%), in 34 visits |
| Without inference: statements / errors / targets | 2,024 / 123 / 48 |
| Reviewed at a 10% budget | 207 |

The plan's "errors make up about 2% of E1 claims" is the claim-level rate (265 / 12,630). At
the sentence level, which is what can be scored, the error rate is 8.3%.

The notes are the human-written ACI-Bench reference notes (the release's `summary` column);
the model outputs that were annotated in the original study were not released.

## E2: PriMock57 human evaluation

228 model notes (10 models, 57 visits), each post-edited by 5 clinicians: 1,140 rows. The 285
rows for the consulting doctor's own note are not used.

- **E2-1 [choice].** A statement is one non-empty line of the model note (the models write one
  sentence per line).
- **E2-2 (plan + [choice]).** A statement is incorrect for a clinician if that clinician deleted
  part of it and the deleted text matches one of that clinician's listed incorrect statements.
  "Matches" means: after lower-casing and reducing to runs of letters and digits, the deleted
  text inside that statement and the listed item share a contiguous run of whole words that is
  the whole of one of them. Deletions of punctuation only do not count. Deleted text is located
  by rebuilding the original note from the post-edit markup (inserted text removed, deleted text
  kept) and aligning it to the model note.
- **E2-3 (plan).** A statement is incorrect overall if at least three of the five clinicians mark
  it incorrect.
- **E2-4 [choice].** In a clinician's list, `!` opens a critical item and `-` a non-critical one;
  a line with neither continues the previous item.
- **E2-5 [choice].** A clinician's mark is critical if any matched item is critical. A statement
  is a target (critical error) if at least three clinicians mark it critical.
- **E2-6 (plan).** Human ceiling: each clinician's marks against the majority (at least three) of
  the other four.

Result:

| | Count |
|---|---|
| Visits / notes | 57 / 228 |
| Statements | 4,922 |
| Error statements (3 or more clinicians) | 822 (16.7%) |
| Target statements (3 or more critical) | 629 (12.8%), in all 57 visits |
| Reviewed at a 10% budget | 492 |
| Best possible recall at 10% | 492 / 629 = 78.2% |

How the matching rule behaves on the data:

- 4,179 of the 4,433 listed incorrect statements (94.3%) are matched to a deletion. The rest
  are mostly partial overlaps (deleted "a fe", listed "a few") or items listed without a deletion.
- 912 of 5,270 clinician-statement pairs with a deletion match no listed item and are not
  counted as incorrect, as the plan's rule requires.
- The original note was recovered exactly for 1,088 of 1,140 post-edits; the other 52 were
  aligned approximately.

Two differences from the plan's text (accepted; the report must state them):

1. The plan says errors are "about 19% of E2 sentences"; this key gives 16.7%.
2. Critical errors outnumber the 10% review budget, so review-budget recall at 10% on E2 cannot
   exceed 78.2% for any system. The evaluation reports this ceiling next to every result.

## Metric and statistics (section 5)

- **Review-budget recall.** Statements of a set are pooled and ranked by score; the top
  `budget% x N` (rounded down) are reviewed; recall is the share of targets among them.
  **[choice]** pooled over the whole set rather than per note; tied scores are resolved in
  expectation.
- Curve: budgets 0% to 30% in steps of 1 point. Secondary: precision-recall area for targets
  and for all errors.
- **Intervals.** Paired bootstrap over visits, 10,000 resamples, seed 20261109, percentile 95%.
- **H1** holds on a set if the interval of ours minus MiniCheck lies above zero; **H2** if the
  lower bound of ours minus Claude is above -5 points. Each must hold on both E1 and E2.
- Secondary results: Holm correction of the bootstrap p-values.
