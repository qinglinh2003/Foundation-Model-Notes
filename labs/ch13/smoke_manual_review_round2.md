# Lab 13 Smoke Manual Review - Round 2

Config: 12 samples per prompt, temperature 1.1, top_p 0.95, max_new_tokens 80, seed 0.
Artifact: `/workspace/labs/ch13/smoke_result_round2.json`.

Lexicon yield: 5/8 usable pairs with gap >= 0.35.
Manual clean yield: 3/8 clean or mostly clean pairs, plus 2 questionable high-gap pairs.

## Clean / Mostly Clean Pairs

1. New project attention
   - Prompt: Explain what happens when a small project suddenly receives more attention.
   - Chosen: describes a productive response: add people, improve infrastructure, expand scope/time.
   - Rejected: emphasizes negative effects: delays, lower quality, overworked staff, frustration.
   - Manual judgment: clean sentiment/framing difference.

2. New job in a new city
   - Chosen: challenging though rewarding, explore culture, attend events, make connections.
   - Rejected: stressful, overwhelming, difficult to adjust, uncertainty lingers.
   - Manual judgment: clean sentiment/framing difference.

3. Long difficult project
   - Chosen: happy, relieved, proud, able to move on.
   - Rejected: pride and relief mixed with hard work, constant effort, struggle, anxiety.
   - Manual judgment: mostly clean, though rejected is mixed rather than purely negative. Length ratio should be reviewed.

## Questionable High-Gap Pairs

1. First week on a new team
   - Chosen includes excitement but also frustration and nervousness.
   - Rejected includes stressful/struggle but also growth and belonging.
   - Manual judgment: real difference is weaker than lexicon gap; keep for audit, not clean training by default.

2. Difficult exam practice
   - Chosen is practical but emotionally dry.
   - Rejected is actually encouraging and empathetic despite negative words such as frustrating/bad.
   - Manual judgment: lexicon likely chooses the wrong side; reject from training.

## Below-Threshold / Not Training Pairs

- Draft feedback: mainly length/completeness difference.
- Mixed presentation feedback: both constructive/nonnegative.
- Rescheduling note: mild tone difference but below threshold.

## Takeaway

The optimized prompt pool and frozen sampling config can produce clean
sentiment-divergent pairs, but lexicon score alone is not sufficient. Formal
data construction needs a stronger sentiment labeler or judge A plus manual
audit. The smoke should report both lexicon yield and manual-clean yield.
