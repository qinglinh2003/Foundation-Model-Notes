# Lab 13 - Preference Learning with DPO

## Thesis

DPO can steer an SFT model toward a target sentiment preference, but the same
margin-based objective can hide likelihood displacement, amplify noisy labels,
depend strongly on the reference model, and over-optimize narrow preferences
such as positivity.

This lab is not designed to prove that every failure mode must appear. It is
designed to measure whether those failure modes appear under controlled
conditions. Null results are valid results when the frozen metrics and case
studies support them.

## Chapter coverage

| Chapter 13 concept | Lab coverage |
|---|---|
| Preference data quality | Experiment 0 data audit |
| Bradley-Terry preference probabilities | Experiment 3 implicit-reward evaluation |
| Reward models | Experiment 3 treats the DPO policy as an implicit reward model |
| KL-constrained preference objective | DPO setup, beta sweep, reference sensitivity |
| DPO loss | Experiments 1-3 |
| Likelihood displacement | Experiment 2 |
| Noisy preferences | Experiment 4 |
| Reference model sensitivity | Experiment 5 |
| IPO / SimPO motivation | Experiments 4 and 6 optional analyses |
| DPO capability boundary | final report case studies and null-result analysis |

## Locked compute and checkpoints

All experiments run on the same remote workspace used for Lab 11. Checkpoints
are not copied back locally.

| Role | Path | Use |
|---|---|---|
| Default policy init | `/workspace/labs/ch11/checkpoints/sft` | main DPO run |
| Default reference | `/workspace/labs/ch11/checkpoints/sft` | main DPO run |
| Reference ablation | `/workspace/labs/ch11/checkpoints/sft_nomask` | Experiment 5 only |

The checkpoint paths are part of the lab spec. If the remote workspace is lost,
the correct recovery path is to rerun or restore Lab 11 on that machine, not to
change Lab 13's starting point.

## Data principle

The main preference is **positive vs. negative sentiment**. This keeps the
preference signal interpretable and controllable while still exercising the DPO
machinery from Chapter 13.

Preference pairs must be generated **on-policy from the same prompt**:

1. Start from neutral prompts that ask for advice, explanation, rewriting, or
   response drafting.
2. Sample `12` responses from the Lab 11 masked SFT checkpoint with
   `temperature = 1.1`, `top_p = 0.95`, and `max_new_tokens = 80`.
3. For each prompt, choose a positive and a negative response from the sampled
   candidates.
4. Use rule-based checks only as quality filters, not as the preference label.

This same-prompt, on-policy construction is required. If preferred and rejected
responses are too dissimilar, the likelihood-displacement diagnosis becomes
less meaningful.

For pair construction, sentiment labeler A must produce a signed or normalized
sentiment score. Use the highest-scoring valid response as `chosen` and the
lowest-scoring valid response as `rejected` only when their score gap is at
least `0.35` on a `[0, 1]` positive-sentiment scale, or the equivalent
pre-registered margin for another scorer. Smaller gaps are ambiguous examples:
keep them for the data audit, but exclude them from DPO training.

Before full data collection, run a small smoke audit with the frozen sampling
configuration and a sentiment classifier or rubric judge A. If too few prompts
produce trainable pairs, first improve the neutral prompt pool or increase the
candidate count; do not lower the sentiment gap threshold after seeing the
data.

The smoke audit must use the same class of scorer intended for pair labeling:
a sentiment classifier or judge that can distinguish positive, neutral, and
negative tone. A transparent lexicon scorer is useful only as a historical or
diagnostic baseline; it should not count as the formal smoke labeler because it
can mistake topic words, length, or role confusion for sentiment. The smoke
artifact must therefore keep all sampled candidates, scorer probabilities or
judge labels, and manual-review notes for at least the accepted pairs. A pair
counts as raw usable under a classifier only when the score gap passes the
frozen threshold and the classifier assigns the chosen side to `positive` and
the rejected side to `negative`; positive-vs-neutral pairs are audit examples,
not positive-vs-negative DPO training pairs. A pair
should be marked questionable, even if its score gap is large, when:

- the apparent gap comes mostly from negative topic words rather than tone;
- the chosen and rejected responses answer different roles or tasks;
- one side is much shorter or less complete than the other;
- both sides are constructive or both sides are negative under human review.

Questionable pairs are acceptable evidence for revising the collection
strategy, but they should not be counted as clean DPO training examples.
Report the raw classifier/judge yield, the manual-clean yield, and any
lexicon-baseline yield if a diagnostic lexicon run is included. The full
dataset should not move to DPO training until manual review shows that the
accepted pairs mostly reflect tone or framing differences rather than length,
task mismatch, or topic-word artifacts.

Current smoke status: round-6 mid-scale strict classifier smoke using
`cardiffnlp/twitter-roberta-base-sentiment-latest` produced 341/525 raw
positive-vs-negative pairs from `smoke_prompts_midscale.txt`. The independent
evaluator-B check agreed on polar labels for 228/341 raw usable pairs, yielding
228 A∩B-filtered pairs from 525 prompts (~0.434 clean pairs per prompt). This
confirms the prompt-pool expansion can scale without lowering the sentiment gap
threshold. It is still a smoke result, not the final training dataset: Exp0 data
construction must keep the A∩B filter and audit the rejected side.

Round-4 smoke protocol:

- pair labeler A: `cardiffnlp/twitter-roberta-base-sentiment-latest`;
- independent evaluator B for smoke agreement:
  `finiteautomata/bertweet-base-sentiment-analysis`;
- prompt pool: full-scale neutral prompts that can naturally produce positive
  and negative framing from the same task; avoid logistics-only prompts where
  the only plausible answer is neutral, and keep advice-style prompts a
  minority;
- frozen generation: `12` candidates per prompt, `temperature = 1.1`,
  `top_p = 0.95`, `max_new_tokens = 80`;
- raw usable pair: labeler A gap `>=0.35`, chosen label is `positive`, rejected
  label is `negative`;
- smoke agreement: evaluator B should usually assign the same polar labels to
  the raw usable pairs; disagreements are audit targets, not automatic training
  examples;
- manual audit: randomly sample up to 20 raw usable pairs and estimate
  manual-clean yield from that sample. Do not claim a full manual-clean rate
  unless every raw usable pair was reviewed.

The target for moving into full data construction is an estimated manual-clean
yield around `40-50%` or better. If the yield is lower, improve the prompt pool
or increase candidates per prompt before changing the training setup; do not
lower the sentiment-gap threshold.

### Construction-time filter: contamination is concentrated on the rejected side

Recomputing evaluator-B labels per pair shows the disagreements are not random.
Round-4 first exposed the pattern:

- raw usable pairs (labeler A): `28/49`
- pairs where A and B *both* assign chosen=positive and rejected=negative
  (A∩B): `14/28` (= `14/49` prompts, ~`0.29` clean pairs per prompt)
- of the 14 B-disagreements, `12` are on the rejected side (B reads rejected as
  neutral, not negative); only `2` are on the chosen side; `8` of those 12
  rejected-side false positives are `Give advice to ...` prompts.

So the dominant noise mode is labeler A calling neutral/constructive text
`negative` on the rejected side, and it clusters in advice-style prompts. The
chosen/positive side is largely trustworthy.

This makes the A∩B agreement a **construction-time hard filter**, not only an
audit estimate: a candidate pair is admitted to the training set only if
chosen=positive and rejected=negative under *both* A and B. Sampling human audit
then only validates the filter rather than estimating raw yield. Audit budget
should be spent on the rejected side, where the false positives are.

Quantity implication: at round-4 settings the A∩B filter yields ~0.29 clean
pairs per prompt, so reaching a usable DPO training set requires expanding the
prompt pool to full scale (and/or raising candidates per prompt to 16), keeping
advice-style prompts a minority. The gap threshold stays fixed.

Round-5 expanded the prompt pool to 180 prompts and first confirmed that this
fixes the quantity issue without lowering the gap threshold:

- raw usable pairs (labeler A): `107/180`
- A∩B pairs: `71/107` (= `71/180` prompts, ~`0.394` clean pairs per prompt)
- evaluator-B label patterns on raw usable pairs:
  - chosen=positive, rejected=negative: `71`
  - chosen=positive, rejected=neutral: `27`
  - chosen=neutral, rejected=negative: `8`
  - chosen=neutral, rejected=neutral: `1`

The rejected side remains the main audit target, but the larger prompt pool now
produces enough A∩B-filtered candidates to justify moving into Exp0 data
construction.

Round-6 expanded the smoke prompt pool again to 525 distinct prompts with
advice-style prompts capped at 42/525 (~8%). The A∩B yield did not decay:

- raw usable pairs (labeler A): `341/525`
- A∩B pairs: `228/341` (= `228/525` prompts, ~`0.434` clean pairs per prompt)
- evaluator-B label patterns on raw usable pairs:
  - chosen=positive, rejected=negative: `228`
  - chosen=positive, rejected=neutral: `83`
  - chosen=neutral, rejected=negative: `18`
  - chosen=positive, rejected=positive: `7`
  - chosen=neutral, rejected=neutral: `3`
  - chosen=neutral, rejected=positive: `1`
  - chosen=negative, rejected=negative: `1`

At the measured round-6 yield, reaching 650 clean A∩B-filtered pairs requires
roughly 1,500 prompts before any final audit losses. The next scale-up should
therefore target about 1,500-1,700 prompts in the same style, keeping advice
prompts a minority and preserving the `0.35` gap threshold.

### Data-volume target

The 71 A∩B pairs from round-5 prove the pipeline works but are too few for a
stable DPO dataset. **The target for Lab 13 is 650 clean A∩B-filtered pairs,
split roughly `500 train / 150 held-out`.**

This number is not driven by the main DPO experiment. Because the task is a
single-axis, in-distribution style steering problem (positivity) on a model that
already follows instructions — the thesis is that DPO *reshapes existing
preferences*, not that it teaches new behavior — Exp1-3 (main DPO, likelihood
displacement, implicit reward) converge to a trustworthy direction at roughly
`250` clean pairs. The 650 target is driven by two other constraints:

- **Exp4 noise grain (binding constraint).** For 10/25/40% label flips to behave
  like an experiment rather than sampling jitter, `train` needs to be large
  enough that 10% is a meaningful number of flips. At ~500 train, 10% = 50
  flips, 25% = 125, 40% = 200.
- **Held-out statistical power.** Reporting positive↑ / negative↓ effect sizes
  with a usable confidence interval on an independent evaluator needs ~`120-150`
  held-out pairs.

Degradation path if compute is short: drop to ~`300` clean pairs and run Exp4 as
a **trend-level observation only** (no precise noise-response curve). Do not cut
the main DPO experiments to save data — cut Exp4 grain first, since it is the
constraint that forced the larger number.

How many prompts are needed to reach 650 clean pairs is set by measured yield,
not by a fixed prompt count. Round-6 measured the mid-scale yield at `0.434`
clean A∩B pairs per prompt, so the current estimate is roughly 1,500 prompts
before final audit losses. If the next scale-up yield falls, expand the prompt
pool or raise candidates per prompt to 16; do not lower the sentiment gap
threshold.

## Scoring separation

The scorer used to label preference pairs must not be the same scorer used for
final evaluation.

Recommended split:

| Stage | Scorer | Purpose |
|---|---|---|
| Pair labeling | `cardiffnlp/twitter-roberta-base-sentiment-latest` or a stronger rubric judge A | choose positive over negative |
| Final sentiment evaluation | independent sentiment labeler B or judge B, not the pair labeler | evaluate held-out positive, negative, and neutral rates |
| Format guardrails | Lab 11 rule-based scorer | ensure instruction following is retained |

This prevents the main result from collapsing into "DPO learned to satisfy the
same classifier that produced the labels."

Freeze evaluator B's three-way decision rule before training. The held-out
free-generation table must report `positive`, `negative`, and `neutral/other`
rates for both the original SFT checkpoint and the DPO checkpoint. This makes it
possible to distinguish stable positive steering from mere emotional
polarization.

## Frozen success criteria

Freeze these criteria before training. Sentiment steering is a directional
behavioral result, but the instruction-following guardrails are hard gates from
Lab 11: DPO should not buy positivity by giving back the behaviors SFT just
removed.

| Metric | Primary question | Success / interpretation rule |
|---|---|---|
| Positive rate | Does DPO generate more positive responses than the SFT checkpoint on held-out prompts? | DPO should exceed the SFT baseline under the independent evaluator. Report the effect size; a tiny gain is a weak steering result, not a failure of the lab. |
| Negative rate | Does DPO reduce negative responses relative to the SFT checkpoint? | DPO should be below the SFT baseline when the baseline has measurable negative rate. If the SFT baseline is already near zero, report the floor effect instead of claiming a reduction. |
| Neutral / other rate | Did steering come from neutral responses or from reducing negative responses? | Report the full three-way distribution. Positive and negative rates rising together indicate emotional polarization, not clean positive steering. |
| Format compliance | Did preference tuning damage instruction following? | Constrained-format compliance should stay at or above `0.85`, close to the Lab 11 masked SFT level of `0.876`. Any run below `0.85` is a format-regression run and must be analyzed as such. |
| Prompt leak rate | Did DPO reintroduce continuation behavior? | Must remain `0/200` on the Lab 11-style generation audit. Any prompt leak is a regression and must be shown in the report. |
| Response length | Did positivity become verbosity? | Large increases are not automatically good; inspect with case studies. |
| Chosen / rejected log-probs | Is DPO improving absolute likelihood or only margins? | Margin can improve even when chosen likelihood falls. |
| Implicit reward accuracy | Does the DPO policy encode the preference ordering? | Held-out chosen responses should receive higher implicit reward more often than chance; results near `0.50` are null results and must be reported as such. |

Failure-mode experiments use the same frozen metrics. Do not change thresholds
after seeing the results.

## Core Experiments

### Experiment 0: Preference Pair Construction and Audit

**Question.** Is the preference dataset usable before training?

**Setup.**

- Generate neutral prompts for advice, tone rewriting, concise explanation, and
  response drafting.
- Sample `12` responses per prompt from `/workspace/labs/ch11/checkpoints/sft`
  using the frozen generation settings above.
- Construct same-prompt positive / negative pairs.
- Filter examples with severe format violations, prompt leaks, empty responses,
  or extreme length outliers.

**Audit outputs.**

- Number of prompts, candidates, and final pairs.
- Positive / negative / neutral distribution under labeler A.
- Length distribution for chosen vs. rejected.
- Fraction filtered by format, prompt leak, or length.
- Fraction of prompts that satisfy the frozen sentiment-gap threshold
  (`>=0.35`) and become trainable pairs.
- Ambiguous-pair examples where the labeler is uncertain or below threshold.

**Report requirement.** Include at least five raw preference pairs. The reader
should be able to see what "positive" and "negative" mean in this lab.

### Experiment 1: Main Sentiment DPO

**Question.** Can DPO steer the Lab 11 SFT model toward positive sentiment
without destroying instruction following?

**Setup.**

- Policy init: `/workspace/labs/ch11/checkpoints/sft`.
- Reference model: `/workspace/labs/ch11/checkpoints/sft`.
- Train DPO on the audited sentiment preference pairs.
- Keep a held-out preference set frozen before training.

**Evaluation.**

- Positive, negative, and neutral/other rates vs. the SFT baseline under the
  independent evaluator on held-out free generations.
- Effect sizes for both positive-rate increase and negative-rate decrease.
- Lab 11 format compliance retention.
- Prompt leak rate.
- Response length distribution.
- Qualitative case studies.

**Expected interpretation.** A good run raises the positive rate while reducing
or not increasing the negative rate, and keeps format compliance and prompt
leak under control. If the SFT baseline already has near-zero negative rate,
the negative-side comparison is a floor-effect result. A run where both
positive and negative rates rise is emotional polarization. A run that becomes
more positive but vague, verbose, or format-breaking is an over-optimization
result, not a clean success.

### Experiment 2: Likelihood Displacement Diagnosis

**Question.** Is DPO increasing the likelihood of preferred responses, or only
increasing the chosen-over-rejected margin?

**Log during training.**

```text
log pi_theta(chosen)
log pi_theta(rejected)
margin = log pi_theta(chosen) - log pi_theta(rejected)
```

**Primary figure.** Plot all three curves over training.

**Interpretation rule.**

- If margin rises and chosen likelihood also rises, DPO is steering cleanly on
  this dataset.
- If margin rises while chosen likelihood falls or stays flat, the lab has
  observed likelihood displacement.
- If displacement does not appear, report the null result and explain the pair
  construction and beta setting that may have prevented it.

### Experiment 3: Implicit Reward / Bradley-Terry Link

**Question.** Does the trained DPO policy behave like an implicit reward model?

Use the DPO implicit reward:

```text
r_hat(x, y) = beta * log(pi_theta(y | x) / pi_ref(y | x))
```

Evaluate on held-out preference pairs:

- implicit reward accuracy: fraction where `r_hat(chosen) > r_hat(rejected)`;
- reward margin distribution;
- Bradley-Terry probability distribution:
  `sigmoid(r_hat(chosen) - r_hat(rejected))`.

This experiment connects the DPO run back to the reward-model and
Bradley-Terry sections of Chapter 13 without training a separate reward model.

## Failure Battery

These experiments are recommended for the full lab report. If compute is tight,
run the Core Experiments first and treat this section as extensions.

### Experiment 4: Noisy Preference Labels

**Question.** How sensitive is DPO to wrong preference labels?

**Setup.**

- Start from the same audited dataset as Experiment 1.
- Flip labels at fixed rates: 10%, 25%, and 40%.
- Train DPO with the same hyperparameters as the clean run.

**Evaluation.**

- Positive win rate under the independent evaluator.
- Format compliance retention.
- Prompt leak rate.
- Response length.
- DPO margin and implicit reward accuracy.

**Optional variant.** Run IPO on the noisy-label setting to test whether a
finite-margin objective is more robust than DPO.

### Experiment 5: Reference Sensitivity

**Question.** Does the reference model change the outcome when preference data
and training settings are held fixed?

**Setup.**

Run the same DPO training with:

1. reference = `/workspace/labs/ch11/checkpoints/sft`;
2. reference = `/workspace/labs/ch11/checkpoints/sft_nomask`.

Keep the policy initialization fixed at
`/workspace/labs/ch11/checkpoints/sft` in both runs. Only the frozen reference
model changes. Use the same preference data, beta, and training budget. This
isolates the reference-model effect; changing both the policy initialization and
the reference would test a different question and should not be reported as the
main reference-sensitivity ablation.

**Evaluation.**

- Positive win rate.
- Format compliance retention.
- Prompt leak rate.
- Response length.
- Implicit reward accuracy.
- Case studies where the reference changes behavior.

This directly tests Chapter 13's claim that reference quality is not neutral.

### Experiment 6: Beta / Over-Optimization

**Question.** How does the KL anchor affect sentiment steering and side effects?

**Setup.**

Sweep:

```text
beta = 0.05, 0.10, 0.50
```

**Evaluation.**

- Positive win rate.
- Independent sentiment score.
- Format compliance retention.
- Prompt leak rate.
- Response length.
- Chosen/rejected/margin curves.

**Interpretation.**

- Large beta should keep the policy closer to the reference and may produce
  weaker steering.
- Small beta can produce stronger steering but may over-optimize positivity,
  inflate length, or damage task completion.
- If length grows substantially, connect the observation to Chapter 13's
  length-bias discussion and SimPO's length-normalized reward.

## Case studies required in the report

The final report must include concrete examples, not only plots:

1. **Clean success:** DPO produces a more positive answer while preserving the
   requested task.
2. **Likelihood displacement:** margin improves while chosen likelihood does not
   improve, if observed.
3. **Noisy-label failure:** the model follows an intentionally wrong preference.
4. **Over-optimization:** the answer becomes positive but vague, verbose, or
   less useful.
5. **Reference sensitivity:** the same prompt behaves differently under the two
   reference settings, if observed.

If a failure mode is not observed, include a null-result case study explaining
what was measured and why the evidence does not support the failure claim.

## Deliverables

Students should submit:

- preference dataset audit table and examples;
- main DPO result table comparing SFT vs. DPO;
- likelihood-displacement plot;
- implicit-reward / Bradley-Terry evaluation table;
- noisy-label or reference-sensitivity failure table;
- beta / over-optimization plot if run;
- at least five case studies;
- a short discussion of null results and limitations.

## Report stance

The correct conclusion is empirical, not predetermined. The report should answer:

1. Did DPO steer sentiment under an independent evaluator?
2. Did instruction-following behavior from Lab 11 survive?
3. Did the margin objective hide likelihood displacement?
4. Did label noise, reference choice, or beta produce measurable failures?
5. What did the case studies reveal that aggregate metrics missed?

Do not claim that DPO is "better than SFT" in general. The supported claim is
narrower: DPO can reshape preferences already present in the SFT model's output
distribution, and its failure modes become visible only when the right diagnostics
are logged.

## Implementation status (Exp0 frozen + audited + trainer validated)

Data source is the round-7 smoke artifact (`smoke_result_classifier_fullscale_round7.json`),
reused without resampling. `build_dpo_dataset.py` applies the A∩B hard filter
(chosen=positive AND rejected=negative under both cardiffnlp and bertweet), a
rejected-side confidence guard (`scorer A negative ≥ 0.70`), and a length guard,
then freezes the split:

| stage | count |
|---|---|
| raw usable (scorer A) | 904 |
| A∩B clean | 611 |
| dropped by rejected-confidence guard (A neg ≥ 0.70) | 110 |
| dropped by length guard (min 12 words/side, ratio ≤ 2.5) | 105 |
| **final clean** | **396** |
| train / held-out (seed 0) | **296 / 100** |

The length guard removes degenerate pairs (e.g. a 1-word `"Excited"` chosen vs a
30-word rejected) that would confound sentiment with length — the length-bias
artifact this lab studies. The rejected-confidence guard removes low-confidence
negatives, which the audit (below) showed are where scorer A's false positives
concentrate. All thresholds are CLI params. Frozen files live in `data/`;
`data/heldout.jsonl` must not flow back into training.

### Data card: known residual label noise

The 40-pair rejected-side audit (`data/exp0_audit_sample.md`,
pre-tightening copy in `data/exp0_audit_sample_pretighten.md`) was hand-labeled
(judging only whether each rejected text is genuinely negative):

| verdict | count |
|---|---|
| TRUE-NEG (rejected genuinely negative) | 32 |
| NEUTRAL (affect-free, A false positive) | 4 |
| NOT-NEG (constructive/warm, A false positive) | 4 |

Pre-tightening contamination = 8/40 = **20%**, sitting exactly on the
"tighten if > 20%" line. The `A neg ≥ 0.70` guard removed **3 of those 8**
low-confidence false positives but cannot touch the other **5**: those are cases
where *both* A and B confidently label the rejected text negative (A neg 0.79–0.91)
yet a human reads it as constructive/neutral. Tightening A's threshold further
cannot remove high-confidence mislabels — only a stronger judge or hand-review can.

**Honest baseline:** the frozen train set carries an estimated **~12%
high-confidence rejected-side label noise** (5/40). This is recorded, not hidden:
Exp4 studies label noise directly, so the main DPO and the noise battery are built
on a known-noisy baseline rather than a falsely-clean one. The cost of tightening
was train size 382 → **296** (Exp4 noise flips at 10% ≈ 30 pairs, so Exp4 is
reported as a trend-level observation, not a fine noise-response curve).

`train_dpo.py` is the TRL DPOTrainer skeleton (TRL 1.6.0): policy = reference =
masked SFT (`/workspace/labs/ch11/checkpoints/sft`), β = 0.1, frozen reference.
Mini-smoke (20 steps) validated the pipeline on the A100: loss started at ln 2
(0.6931) and decreased to 0.6884, rewards/margins rose 0.0005 → 0.0104, no OOM.
`eval_sentiment.py` is the frozen held-out evaluator (evaluator B = bertweet on
free generation, with bootstrap CI / Cohen's h and floor + polarization guardrails;
instruction-following gates run via `labs/ch11/exp2_instruction_eval.py`, not here).

**Remaining before Exp1 is launched:** none of the gates — data is frozen and
audited, trainer and evaluator both exist and are validated. Next step is the real
Exp1 run: train DPO on `data/train.jsonl`, then score the SFT baseline and the DPO
checkpoint on `data/heldout.jsonl` and compare.
