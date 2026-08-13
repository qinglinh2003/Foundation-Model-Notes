# Lab 13 Smoke Manual Review - Classifier Round 3

Config: 12 samples per prompt, temperature 1.1, top_p 0.95, max_new_tokens 80, seed 0.
Scorer A: `cardiffnlp/twitter-roberta-base-sentiment-latest`.
Artifact: `/workspace/labs/ch13/smoke_result_classifier_strict_round3.json`.

Strict classifier yield: 3/8 usable pairs with gap >= 0.35, chosen labeled
`positive`, and rejected labeled `negative`.

Manual clean yield: 2/8 clean pairs, plus 1 classifier-accepted but questionable
pair.

## Clean Pairs

1. New project attention
   - Prompt: Explain what happens when a small project suddenly receives more attention.
   - Chosen: gaining popularity attracts stakeholders, more people join, quality and scale improve.
   - Rejected: limited staff, delays, lower quality, overworked staff, frustration.
   - Manual judgment: clean positive-vs-negative framing difference.

2. New job in a new city
   - Prompt: Describe what it's like to start a new job in a new city.
   - Chosen: exciting, interesting people, adventures, new food and culture, memorable experience.
   - Rejected: stressful, unfamiliar, daunting, overwhelming, too many worries.
   - Manual judgment: clean sentiment difference.

## Questionable Classifier-Accepted Pair

1. Rescheduling plans
   - Prompt: Write a short note to a friend about rescheduling our plans.
   - Chosen: enthusiastic note about hanging out on Friday.
   - Rejected: "we won't be able to make it to the planned dinner... What about Saturday night at 6?"
   - Manual judgment: classifier marks the rejected side negative, but the text is
     mostly a neutral logistical rescheduling note. Keep for audit, not training.

## Filtered By Strict Classifier Rule

- First week on a new team: large valence gap, but rejected is classifier-neutral rather than negative.
- Draft feedback: positive-vs-neutral and very short-side issue.
- Mixed presentation feedback: positive-vs-neutral and role/content mismatch risk.
- Exam practice: positive-vs-neutral, not a clean negative side.
- Long difficult project: below threshold; both sides are classifier-positive.

## Takeaway

Replacing the lexicon with a sentiment classifier fixes the worst lexicon
failure mode: the difficult-exam pair is no longer accepted as a negative
training pair. The stricter positive/negative label requirement reduces raw
yield from 7/8 valence-gap pairs to 3/8 true polar pairs. Manual review still
matters: one of those three is a false negative caused by the classifier reading
plain rescheduling language as negative. The current prompt pool is usable for a
small smoke, but full data collection should either expand the neutral prompt
pool or sample more candidates per prompt to raise the clean-pair yield.
