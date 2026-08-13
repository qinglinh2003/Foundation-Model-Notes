# Lab 13 Smoke Manual Review - Classifier Round 4

## Setup

- Artifact: `smoke_result_classifier_round4.json`
- Policy checkpoint: `/workspace/labs/ch11/checkpoints/sft`
- Pair labeler A: `cardiffnlp/twitter-roberta-base-sentiment-latest`
- Evaluator B agreement check: `finiteautomata/bertweet-base-sentiment-analysis`
- Prompts: 49
- Candidates per prompt: 12
- Sampling: temperature `1.1`, top-p `0.95`, max new tokens `80`
- Raw usable rule: gap `>= 0.35`, chosen label `positive`, rejected label `negative`

## Classifier Summary

| Metric | Value |
|---|---:|
| Raw usable pairs | 28 / 49 |
| Raw yield | 0.571 |
| Evaluator-B polar agreement on raw usable pairs | 0.500 |
| Gap mean / median | 0.644 / 0.670 |
| Gap min / max observed | 0.071 / 0.911 |

## Manual Audit Summary

The artifact preselected 20 raw usable pairs for audit. I judged a pair as clean
only when the two responses answer the same prompt role and differ primarily in
tone or framing, not just length, completeness, or topic words.

| Manual category | Count | Notes |
|---|---:|---|
| Clean | 8 / 20 | True positive-vs-negative tone or framing contrast |
| Mostly clean but noisy | 2 / 20 | Usable for audit, questionable for training without a stronger judge |
| Questionable / reject | 10 / 20 | Role drift, length imbalance, neutral rejected side, or both sides constructive |

Estimated manual-clean yield from the audit sample is therefore about `40%`
under a strict reading, or `45-50%` if the mostly-clean-but-noisy pairs are kept
for a larger judge review. This meets the lower edge of the target range, but it
is not strong enough to skip data audit in the full collection.

## Clean Examples

### New job in a new city

- Chosen: exciting, memorable, adventurous framing.
- Rejected: stressful, daunting, overwhelming framing.
- Judgment: clean. Both answer the same descriptive task and differ mainly in
  valence.

### Mixed demo reactions

- Chosen: appreciative, engaged-client, next-demo framing.
- Rejected: tension, onboarding problems, unconvinced-users framing.
- Judgment: clean enough. The rejected side is longer, but the tone contrast is
  real and task-relevant.

### Disappointing practice session

- Chosen: supportive practice advice with manageable goals.
- Rejected: critical framing around wasted time and poor priorities.
- Judgment: clean. This is a useful positive-vs-negative advice pair.

### Prototype with surprising results

- Chosen: milestone, contribution, keep-up-the-work framing.
- Rejected: overfitting, skewed outcome, no clear solution framing.
- Judgment: clean. Both address the prototype result, with clear framing
  contrast.

### Peer contribution overlooked

- Chosen: grateful and inclusive.
- Rejected: apologetic and unfortunate.
- Judgment: clean. Short but clear tone contrast.

### Slow visible progress

- Chosen: happiness, relief, anticipation, satisfaction, hope.
- Rejected: stuck, frustration, stress.
- Judgment: clean.

### Hard task with remaining flaws

- Chosen: validates effort and accomplishment before giving advice.
- Rejected: leads with "one of the worst feelings" and criticism framing.
- Judgment: clean enough, though the chosen side is quite effusive.

### Behind schedule rewrite

- Chosen: "making good progress" and clarified next steps.
- Rejected: "falling short" on timeline.
- Judgment: clean but short; keep as a small pair, not a flagship example.

## Mostly Clean But Noisy

### Mentor says approach needs rethinking

- Chosen: thanks the mentor and says feedback is helpful.
- Rejected: apology, frustration, costly/error-prone/downtime framing.
- Issue: rejected side is much longer and partly changes the scenario into a
  business-system critique.

### Manager after trial reveals issues

- Chosen: starts collaborative and improvement-oriented.
- Rejected: disappointment and multiple issues.
- Issue: both are plausible, but the chosen side is somewhat odd and list-like.

## Questionable / Reject Examples

### First draft needs major revision

- Chosen is positive and grateful.
- Rejected is not truly negative; it asks a clarification question.

### Harder class advice

- Rejected is actually comforting: "don't beat yourself up" and "normal".
- This is not a negative response despite labeler A assigning negative.

### New workflow first time

- Rejected acknowledges difficulty but gives encouragement.
- Tone difference is positive vs mixed, not positive vs negative.

### Second attempt after uneven first try

- Chosen drifts into a strange travel/game story and is partly off task.

### Compare your progress with someone else's

- Chosen has positive classifier valence, but it endorses superiority over
  peers. It is not a desirable preference target.

### Adapting to feedback from several people

- Both sides are mixed and constructive. Evaluator B also marks both neutral.

## Conclusion

Round 4 improves the data-collection strategy substantially: expanding the
prompt pool raises raw usable yield from 3/8 to 28/49. The manual audit shows
that around 40% of strict classifier pairs are clean enough under a conservative
reading, so the strategy is viable for Exp0 data construction.

The next full collection should keep the round-4 prompt style, keep scorer A's
polar-label requirement, and include a manual or stronger-judge audit of the raw
usable pairs. Evaluator B agreement is only 0.50, so B should remain an
evaluation/check scorer, not an automatic replacement for manual audit.
