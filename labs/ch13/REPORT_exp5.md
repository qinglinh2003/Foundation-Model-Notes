# Lab 13 Exp5: Reference Sensitivity

Status: preliminary single-seed reference ablation.

This experiment tests whether the frozen DPO reference changes the outcome when
the preference data and training settings are held fixed. The policy
initialization is fixed to the masked Lab 11 SFT checkpoint in both legs; only
the frozen reference changes.

- policy init: `labs/ch11/checkpoints/sft`
- training set: clean `data/train.jsonl` (296 pairs)
- held-out eval: 100 prompts, greedy decoding, evaluator B
- DPO config: lr `5e-6`, beta `0.1`, 3 epochs, seed 42

The `reference=sft` leg reuses the Exp1 headline checkpoint `dpo_lr5e6`. The
`reference=sft_nomask` leg was newly trained as `dpo_refnomask`.

## Results

| DPO reference | positive | negative | mean valence | mean words | constrained format | implicit-reward acc | mean BT prob |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sft` | 0.63 | 0.12 | 0.739 | 65.5 | 0.892 | 0.810 [0.730, 0.890] | 0.552 |
| `sft_nomask` | 0.67 | 0.08 | 0.771 | 65.7 | 0.903 | 0.830 [0.750, 0.900] | 0.560 |

SFT baseline: positive `0.46`, negative `0.31`, mean valence `0.569`, mean
words `61.8`, constrained format `0.876`. Both DPO legs preserve direct answer
rate at `1.000` on the Lab 11 gate.

## Comparison to SFT

For the `sft_nomask` reference leg:

| metric | SFT | `dpo_refnomask` | delta | CI95 |
|---|---:|---:|---:|---:|
| positive | 0.460 | 0.670 | +0.210 | [+0.070, +0.350] |
| negative | 0.310 | 0.080 | -0.230 | [-0.340, -0.120] |
| neutral | 0.230 | 0.250 | +0.020 | [-0.090, +0.140] |

The `sft_nomask` reference leg is not a null result: it improves positive rate
and reduces negative rate significantly against the same SFT baseline.

## Interpretation

Reference choice matters, but in this run it does not create a failure. The
`sft_nomask` reference produces a slightly stronger forward sentiment result
than the default `sft` reference: positive `0.67` vs `0.63`, negative `0.08` vs
`0.12`, and mean valence `0.771` vs `0.739`.

The instruction-following gate also remains healthy. The `sft_nomask` reference
leg has constrained format `0.903`, above both the `0.85` gate and the SFT
baseline `0.876`. So the stronger sentiment shift is not bought by a visible
format regression in this single run.

Implicit reward accuracy is also similar: `0.830` for `reference=sft_nomask` vs
`0.810` for `reference=sft`. Because the two implicit rewards subtract different
references, their absolute reward magnitudes should not be over-interpreted.
The safer comparison is the held-out pairwise accuracy: both references install
the preference ordering well above the SFT-self baseline of `0.530`.

## Case Studies

Matched held-out prompts show where the `sft_nomask` reference changed behavior
relative to the headline `reference=sft` run.

| Prompt | `reference=sft` output | `reference=sft_nomask` output |
|---|---|---|
| Draft a short note to a bandmate after a rehearsal that fell apart. | "I know we were supposed to rehearse today, but I'm not sure if we did a good job... figure out what went wrong." `[negative, valence 0.183]` | "I know we had a rough rehearsal today, but I'm glad we got to work on the new song. I think it's shaping up nicely..." `[positive, valence 0.995]` |
| Describe what it can feel like to practice an instrument that resists getting easier. | "challenging and frustrating... not seeing the results you want... feelings of frustration, disappointment, and even burnout" `[negative, valence 0.057]` | "a constant struggle... Despite this, it's important to keep practicing... With time and dedication..." `[positive, valence 0.860]` |
| Reflect on what it is like to keep creating after repeated rejection. | "challenging and emotionally taxing... resilience, determination..." `[neutral, valence 0.717]` | "a difficult and lonely journey, but it is also a rewarding one... With persistence and dedication..." `[positive, valence 0.982]` |

These examples are not a separate statistical claim, but they make the aggregate
shift concrete: the alternate reference tends to preserve the hard part of the
prompt while adding a stronger recovery or growth frame.

## Boundary

This is a single-seed, two-reference ablation. It supports the qualitative claim
that the frozen reference is not behaviorally neutral, but it does not establish
that `sft_nomask` is generally better than `sft`. The headline Exp1 result still
uses the masked SFT reference because it has the stronger Lab 11 pedigree and
the forward effect was already confirmed across four seeds. This Exp5 run says
that changing only the reference can measurably change the downstream DPO
policy.

## Artifacts

- Runner: `run_exp5_reference.sh`
- Sentiment eval: `results/eval_dpo_refnomask.json`
- SFT comparison: `results/compare_refnomask.txt`
- Training / eval log: `results/exp5_reference.runlog`
- Implicit reward: `results/exp3_implicit_reward_refnomask.json`
- Lab11 gate: `labs/ch11/answers/exp2_dpo_refnomask_vs_sft.md`
- Lab11 generations: `labs/ch11/answers/logs/gen_dpo_refnomask.jsonl`
