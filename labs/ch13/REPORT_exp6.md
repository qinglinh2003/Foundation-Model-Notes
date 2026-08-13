# Lab 13 Exp6: Beta Sweep / Over-Optimization

Status: preliminary single-seed beta response sweep.

This experiment tests how the DPO beta parameter changes forward sentiment
steering and instruction-following side effects. It keeps the working Exp1
configuration fixed except for beta:

- policy init/reference: `labs/ch11/checkpoints/sft`
- training set: clean `data/train.jsonl` (296 pairs)
- held-out eval: 100 prompts, greedy decoding, evaluator B
- DPO config: lr `5e-6`, 3 epochs, seed 42
- beta values: `0.05`, `0.10`, `0.50`

The `0.10` point reuses the Exp1 headline checkpoint `dpo_lr5e6`; `0.05`
and `0.50` were retrained for this sweep.

## Held-Out Results

Plot: `results/exp6_beta_curve.png`

| beta | positive | negative | mean valence | mean words | constrained format | final raw log-ratio margin |
|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.60 | 0.12 | 0.725 | 66.3 | 0.898 | 4.686 |
| 0.10 | 0.63 | 0.12 | 0.739 | 65.5 | 0.892 | 4.365 |
| 0.50 | 0.55 | 0.15 | 0.692 | 64.4 | 0.887 | 3.236 |

SFT baseline: positive `0.46`, negative `0.31`, mean valence `0.569`,
mean words `61.8`, constrained format `0.876`.

The raw log-ratio margin is reported as `rewards/margins / beta` from the
final logged training step. The logged DPO reward margin itself is beta-scaled,
so direct reward-margin comparison across beta would be misleading.

## Comparison to SFT

| beta | positive delta vs SFT | positive CI | negative delta vs SFT | negative CI |
|---:|---:|---:|---:|---:|
| 0.05 | +0.14 | [+0.00, +0.28] | -0.19 | [-0.31, -0.08] |
| 0.10 | +0.17 | [+0.03, +0.31] | -0.19 | [-0.31, -0.08] |
| 0.50 | +0.09 | [-0.05, +0.23] | -0.16 | [-0.28, -0.04] |

## Interpretation

The beta response is directional but not a dramatic over-optimization failure.

The headline `beta=0.10` remains the best point in this small sweep: it has the
highest held-out positive rate (`0.63`) and mean valence (`0.739`) while keeping
negative rate at `0.12` and passing the format gate (`0.892`).

The smaller `beta=0.05` point is close to the headline result but does not
strictly improve it. It has mean valence `0.725`, positive rate `0.60`, and the
same negative rate `0.12`. Its positive gain over SFT is borderline because the
bootstrap CI touches zero. Crucially, it does not show the expected format
failure: constrained format compliance is `0.898`, above both the `0.85` gate
and the SFT baseline.

The larger `beta=0.50` point is weaker, matching the KL-anchor expectation.
It still reduces negative outputs relative to SFT (`0.31 -> 0.15`), but the
positive rate is only `0.55` and the positive CI includes zero. Its final raw
log-ratio margin is also smaller (`3.236`) than the `0.05`/`0.10` points.

So the observed trend is: large beta weakens steering; small beta does not buy
clear additional steering and does not break format under this short training
budget. The over-optimization failure mode was not triggered by `beta=0.05` in
this setting.

## Boundary

This is a single-seed, three-point sweep. It is enough for a qualitative
beta-response result, not a finely estimated optimum. The sweep changes beta
only; more aggressive over-optimization could still appear with more epochs,
higher learning rate, smaller beta values, or a more brittle preference dataset.

## Artifacts

- Sweep runner: `run_exp6_beta.sh`
- Plot script: `plot_exp6.py`
- Curve: `results/exp6_beta_curve.png`
- Sentiment evals: `results/eval_dpo_b0.05.json`, `results/eval_dpo_lr5e6.json`, `results/eval_dpo_b0.50.json`
- SFT comparisons: `results/compare_b0.05.txt`, `results/compare_b0.50.txt`, Exp1 comparison for `beta=0.10`
- Training trajectories: `results/exp6_traj_b0.05.json`, `results/displacement_fwd_lr5e6.json`, `results/exp6_traj_b0.50.json`
- Lab11 gates: `results/lab11_gates/exp2_dpo_b0.05_vs_sft.md`, `results/lab11_gates/exp2_dpo_b0.50_vs_sft.md`
