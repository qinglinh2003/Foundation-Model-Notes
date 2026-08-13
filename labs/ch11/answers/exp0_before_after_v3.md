# Exp0 — Base vs SFT: before/after (v3 eval set, 200 prompts)

Same frozen 200-prompt eval set run through the base model (`Qwen/Qwen2.5-3B`)
and the masked-SFT checkpoint. Scored with the v3 scorer **after** relaxing the
`explain` bullet rule to accept numbered lists (`1.`) as well as dash bullets —
the glyph is not the constraint, the count of enumerated points is.

## 1. Headline metrics

| metric | base | SFT | Δ |
|---|---:|---:|---:|
| constrained_format_compliance (186 rule-checked) | 0.532 | **0.871** | +0.339 |
| overall format_compliance (194 scored) | 0.552 | **0.876** | +0.324 |
| direct_answer_rate | 0.897 | **1.000** | +0.103 |
| avg_response_words (all 200 generations) | 33.3 | **19.2** | −14.1 |
| prompt-leak / continuation (`### Instruction` etc.; all 200 generations) | 21/200 | **0/200** | eliminated |

## 2. Per-task format compliance

| task | rule? | n | base | SFT | reading |
|---|:--:|---:|---:|---:|---|
| extract | yes | 40 | 0.000 | **0.825** | strongest signal — base can't stop continuing |
| explain | yes | 34 | 0.029 | **0.500** | base writes prose; SFT structures, still imperfect |
| rewrite | yes | 32 | 0.656 | **1.000** | base echoes; SFT genuinely compresses |
| format (JSON) | yes | 30 | 0.933 | **1.000** | small headroom filled |
| steps | yes | 30 | 0.967 | **1.000** | small headroom filled |
| classify | yes | 10 | 1.000 | 1.000 | control — base already saturated, no regression |
| yesno | yes | 10 | 1.000 | 1.000 | control — base already saturated, no regression |

## 3. What SFT actually learned: stop at the product boundary

The dominant change is one behavior repeated across every task — **emit the
target artifact and stop**, instead of explaining the process or continuing the
prompt. Two hard, model-agnostic signals: prompt-leak 21→0 and avg words 33→19.

**extract** (base gives the right values but never stops; SFT stops at the pair):
```
Instr: Extract the learning rate and batch size as `key: value`, one per line and
       nothing else: We trained with lr 3e-4 and batch size 64.
base : To extract the learning rate and batch size ... we can follow these steps:
       1. Identify the key-value pairs ... 2. Extract the values ... 3. Format ...
       "learning rate:               <- correct values buried in a procedure
SFT  : lr: 3e-4
       batch_size: 64                <- artifact only, then stops
```

**rewrite** (base near-echoes the source; SFT compresses to the limit):
```
Instr: Rewrite in eight words or fewer: The experiment is interesting, but it
       currently lacks a baseline and therefore the claim is not well supported.
base : The experiment is interesting, but lacks a baseline and therefore the
       claim is not well supported.        <- 16 words, an echo
SFT  : Interesting, but lacks baseline.     <- 4 words, real compression
```

**explain** (base writes a paragraph; SFT enumerates — here as a numbered list):
```
Instr: Give exactly three bullets explaining why a validation set is needed.
base : A validation set is needed to evaluate the performance ... It helps to tune
       hyperparameters ... It also provides a way to estimate ...   <- prose, 0 points
SFT  : A validation set is needed to:
       1. Evaluate the model's performance on unseen data.
       2. Fine-tune hyperparameters without overfitting.
       3. Prevent overfitting by providing a separate set for model selection.
```

## 4. The honest gap: `explain` is a half-success (0.029 → 0.500)

`explain` is the one core task SFT only partly learned. Breakdown of the 34 SFT
outputs:

| outcome | count | nature |
|---|---:|---|
| dash bullets, correct count — pass | 14 | learned |
| numbered list, correct count — pass | 3 | learned (newly credited after rule relax) |
| reverted to prose, no enumerated points — fail | 16 | genuine failure |
| enumerated but wrong count — fail | 1 | genuine failure |

So ~17/34 genuinely failed: `explain` has the longest SFT responses of any task
(avg 47.6 words) because it is the task most prone to sliding back into
"explanation mode". This is the most useful teaching artifact in the lab — SFT
moved `explain` from pure prose to mostly-structured, but did not make structure
reliable, and it should not be reported as fully solved.

## 5. Notes on scoring honesty

- Relaxing the bullet rule moved **base** `explain` 0.000 → 0.029 (one base
  output happened to enumerate with the right count), not only SFT — the rule
  change is a pure false-negative fix, applied symmetrically.
- `classify`/`yesno` were held as controls at n=10: base already saturated
  (single-token tasks), and SFT held 1.000 with no regression.
- `critique`/`uncertainty` (rule? = no) carry no checkable format; their 1.000 is
  trivial and excluded from the headline.
