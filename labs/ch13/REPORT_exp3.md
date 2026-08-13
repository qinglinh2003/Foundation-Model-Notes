# Lab 13 — Experiment 3 Report (draft): Implicit Reward / Bradley-Terry Accuracy

**Status:** draft / preliminary. Single forward checkpoint (`dpo_lr5e6`,
lr=5e-6 / β=0.1 / 3 epochs / seed=42), the frozen Exp1 main-DPO setup. Offline
scoring on the frozen pairs, no retraining.

**Headline:** The DPO **implicit reward** `r̂(y)=β·(logπ_θ(y)−logπ_ref(y))`
ranks held-out preference pairs **81.0%** correctly (CI95 [0.730, 0.890]), far
above the SFT-self baseline of **53.0%** (≈ chance). On the optimized train set
it fits **95.3%**. So the learned reward **generalizes** — but the implied
Bradley-Terry confidence is **soft**: mean `P_BT(chosen>rej)=0.552` held-out,
because β=0.1 deliberately shrinks the reward magnitude even when the ordering
is right.

---

## 1. Question

DPO never trains an explicit reward model; it defines an *implicit* one. For any
completion `y` given prompt `x`:

    r̂(x, y) = β · ( log π_θ(y|x) − log π_ref(y|x) )

Two things to measure on held-out pairs the model never optimized:

1. **Pairwise accuracy** — how often is `r̂(chosen) > r̂(rejected)`? This is the
   sign of the implicit-reward margin and tests whether the learned preference
   *ordering* generalizes.
2. **Bradley-Terry preference probability** —
   `P_BT(chosen>rej) = σ(r̂(chosen) − r̂(rejected))`. The shared log-partition
   `log Z(x)` cancels in the difference, so this is well defined. It tests the
   *confidence* of the implied preference, not just its sign.

## 2. Setup (frozen)

- **Models:** policy = `labs/ch13/checkpoints/dpo_lr5e6`; reference =
  `labs/ch11/checkpoints/sft` (init = ref, the Exp1 main run).
- **β = 0.1**, matching training (the implicit reward must use the same β the
  loss used, or the magnitude is meaningless).
- **Scoring:** per-pair completion log-prob under both models, prompt masked,
  training-time tokenization — identical convention to Exp2's `score_logps.py`.
  `exp3_implicit_reward.py` dumps every pair's `r̂_chosen`, `r̂_rejected`,
  margin, and BT prob (not just means) so the headline is recomputable.
- **Two sets:** held-out (n=100, generalization — the load-bearing number) and
  train (n=296, the optimized set — fit reference).
- **Baseline:** SFT-self accuracy = how often the *reference* model already
  ranks chosen>rejected by its own raw margin. This isolates what DPO added vs
  what the base model already preferred.

## 3. Results

| set | DPO implicit-reward acc | SFT-self baseline | mean BT prob | mean r̂ margin |
|---|---:|---:|---:|---:|
| **held-out (n=100)** | **0.810** [0.730, 0.890] | 0.530 [0.430, 0.620] | 0.552 | +0.2104 |
| train (n=296) | 0.953 [0.926, 0.976] | 0.510 [0.453, 0.568] | 0.600 | +0.4127 |

(Accuracies recomputed from the dumped per-pair data; they match the reported
values exactly.)

## 4. Reading

**1. The learned reward generalizes.** Held-out pairwise accuracy 0.810 is far
above the SFT-self baseline 0.530 — and the two CIs do not overlap. The base SFT
model is essentially at chance (0.51–0.53) at ranking these pairs by its own
likelihood, which is expected: the preference labels came from the scorer
ensemble (Exp0), not from the model's prior. DPO is what installed the ordering,
and it holds on pairs never optimized.

**2. There is a fit→generalization gap, and it is modest.** Train 0.953 →
held-out 0.810. The 0.95 train fit is consistent with the Exp1 in-training
`rewards/accuracies ≈ 0.92`; the ~14-point drop to held-out is the honest
generalization gap, not overfitting collapse.

**3. The implied BT confidence is soft — this is the β story, not a weakness.**
Mean `P_BT = 0.552` held-out even though 81% of pairs are ranked correctly.
Reason: `P_BT = σ(β·Δlogratio)`, and β=0.1 scales the logit down, so even
correctly-ordered pairs sit near 0.5 in *probability*. So "the model knows which
is better 81% of the time" and "the model is only ~55% confident under the BT
readout" are both true and not in tension — accuracy reads the sign, BT prob
reads the β-shrunk magnitude. Reporting both avoids overclaiming a sharp reward.

**4. Consistent with Exp2.** The held-out r̂ margin (+0.21) is positive and
driven by the same asymmetry Exp2 found (margin grows mainly by suppressing
rejected). Exp3 confirms that asymmetric margin still produces a *correctly
generalizing* ranker.

## 5. Limitations

- Single seed (42), single checkpoint, n=296/100. The held-out accuracy is a
  bootstrap CI on one run, not a cross-seed average. (Exp1 showed the *behavioral*
  forward effect is stable across 4 seeds; this implicit-reward readout was not
  re-run per seed.)
- BT probability is reported at the training β=0.1. It is a property of the
  (reward, β) pair, not a temperature-free statement about preference strength.
- Held-out is in-distribution (same prompt source as train); no out-of-domain
  generalization tested here.

## 6. Verdict

DPO's implicit reward is a **real, generalizing preference ranker** on this task
(held-out 0.810 vs chance 0.530), with a **soft BT confidence** that is the
expected consequence of β=0.1. No pathology; this is the healthy counterpart to
the Exp2 displacement null. Open items for Lab 13: Exp4–6 failure battery
(label-noise robustness, etc.).

## 7. Artifacts

- `results/exp3_implicit_reward_heldout.json` — held-out, per-pair r̂ + BT.
- `results/exp3_implicit_reward_train.json` — train, per-pair r̂ + BT.
- `exp3_implicit_reward.py` — implicit-reward / BT scorer (reuses Exp2 logp
  convention; dumps per-pair data for recomputation).
