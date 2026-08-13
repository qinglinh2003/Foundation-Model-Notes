# Lab 13 — Consolidated Report: DPO Sentiment Steering & Failure Battery

**Status:** released (go-live judgment in `REPORT_lab13_launch.md`). Merges Exp0–Exp6 from the per-experiment reports
(`REPORT_exp1.md`–`REPORT_exp6.md`) into a single Lab-level narrative. All numbers
are carried from those frozen reports / their `results/*.json` artifacts, not
re-derived from memory.

**Scope.** One masked-SFT checkpoint (Qwen2, Lab 11), one frozen preference set
(296 train / 100 held-out), and the question: *can DPO reshape a single sentiment
axis without breaking instruction-following, and how does that result behave under
the standard DPO failure modes (displacement, implicit-reward generalization,
label noise, reference choice, β / over-optimization)?*

**One-paragraph verdict.** With a fair training strength (**lr = 5e-6, β = 0.1,
3 epochs**), DPO steers the SFT toward positive sentiment **significantly,
bidirectionally, not via length, stable across 4 seeds, and passing both Lab 11
hard gates** (Exp1). The mechanism is **rejected-suppression-dominated, with no
likelihood displacement** — chosen log-prob *rises* (Exp2) — and the resulting
**implicit reward generalizes** to held-out pairs at 81% pairwise accuracy
(Exp3). The failure battery is consistent with this: steering degrades under
label noise, **systematic flips ~2× faster than symmetric random** (Exp4); the
**frozen reference is not behaviorally neutral** (Exp5); and **β = 0.10 is the
best point**, with no over-optimization failure triggered at β = 0.05 (Exp6). A
seed-stable **positive/negative asymmetry** runs through the whole lab: pushing
*with* the SFT's helpful/positive prior is easy; pushing *against* it is harder
and partially power-limited — direct support for the chapter thesis that *DPO
reshapes an existing prior rather than injecting a new capability.*

---

## 0. Shared setup (frozen across all experiments)

| Component | Value |
|---|---|
| Policy init = reference | `labs/ch11/checkpoints/sft` (Qwen2, masked SFT) |
| Working DPO config | lr = 5e-6, β = 0.1, 3 epochs, seed = 42, TRL 1.6.0 `DPOTrainer`, frozen reference |
| Train / held-out | 296 / 100 preference pairs (seed-0 split, held-out never flows back) |
| Sentiment evaluator | independent evaluator **B** (bertweet) on greedy free generations, bootstrap 95% CI, Cohen's h |
| Instruction gates | Lab 11 `exp2_instruction_eval.py`: constrained format compliance (≥0.85) + direct-answer rate (0 prompt leak) |
| SFT baseline (held-out) | positive 0.46 · negative 0.31 · neutral 0.23 · mean_valence 0.569 · mean_words 61.8 · format 0.876 |

---

## Exp0 — Data construction & audit (frozen)

On-policy pairs from the round-7 smoke artifact, filtered with an **A∩B hard
filter** (chosen=positive AND rejected=negative under *both* cardiffnlp and
bertweet), a rejected-confidence guard (scorer A negative ≥ 0.70), and a length
guard:

| stage | count |
|---|---:|
| raw usable (scorer A) | 904 |
| A∩B clean | 611 |
| dropped by rejected-confidence guard | 110 |
| dropped by length guard | 105 |
| **final clean** | **396** |
| **train / held-out (seed 0)** | **296 / 100** |

**Honest data card.** A 40-pair hand audit of the rejected side puts
pre-tightening contamination at 8/40 = 20%. The confidence guard removed 3 of
those 8; the other **5 are high-confidence mislabels** (both A and B confidently
call them negative, a human reads them as constructive). So the frozen train set
carries an estimated **~12% high-confidence residual label noise** — recorded,
not hidden. This is exactly why Exp4 studies label noise directly: the main DPO
is built on a *known-noisy* baseline, and the length guard removes degenerate
short/long pairs that would otherwise confound sentiment with length.

---

## Exp1 — Main sentiment DPO (headline result)

**Sentiment (held-out, evaluator B, n=100, vs SFT):**

| Metric | SFT | DPO `dpo_lr5e6` | Δ | 95% CI | sig |
|---|---:|---:|---:|---|:--:|
| positive_rate | 0.46 | **0.63** | **+0.17** | [+0.03, +0.31] | ✅ |
| negative_rate | 0.31 | **0.12** | **−0.19** | [−0.31, −0.08] | ✅ |
| neutral_rate | 0.23 | 0.25 | +0.02 | — | ns |
| mean_valence | 0.569 | **0.739** | +0.170 | — | — |
| mean_words | 61.8 | 65.5 | +3.7 | — | — |

Both sides significant (Cohen's h = +0.34 / −0.47); not polarization, not a
length hack.

**Cross-seed robustness (4 seeds).** Retraining at seeds {1,2,3} and re-evaluating:
positive **0.61 ± 0.03**, negative **0.11 ± 0.01**, valence **0.736 ± 0.010**,
zero sign disagreement (every seed positive 0.57–0.63, negative 0.10–0.12). The
forward effect is **not** a single-seed accident.

**Instruction gates (Lab 11, greedy):** constrained format compliance
**0.892** (≥0.85 ✅, *above* SFT 0.876, `explain` subtask 0.500→0.588);
direct-answer rate **1.000** (0 prompt leak ✅). Format did not regress despite
aggressive rejected-suppression.

**Dose-response (why early runs were flat).** lr 5e-7 / 1e-6 were *undertrained*
(loss ≈ ln2, margins ≈ 0, held-out Δ ns); lr 5e-6 is the working point (loss
0.70→0.51, margins ≈ 0.45, acc 0.92–0.975). The early "DPO ≈ SFT" reading was an
under-training artifact, not a property of the task.

**Reverse-DPO control (asymmetry).** Swapping chosen/rejected does *not* mirror
forward. At β = 0.10 neither side is significant; reverse needs β lowered to 0.03
to recover one side, and across 4 seeds gives positive↓ −0.17 ± 0.03 (3/4 seeds
sig) but negative↑ +0.12 ± 0.02 (only 1/4 sig). **β is part of the "not
significant," but β does not remove the asymmetry** — and the β = 0.03 reverse
checkpoint *fails* the format gate (0.833 < 0.85), so it is valid as evidence for
the asymmetry but is not a clean usable reverse model. Case studies confirm the
qualitative move in both directions: forward **reframes toward
hope/growth without deleting the hard part**; reverse **strips the redemptive
closing**, leaving the bleak core — "reshape, don't inject," in mirror.

**→ Exp1 is clean on both axes; `dpo_lr5e6` is the main DPO checkpoint.**

---

## Exp2 — Likelihood displacement (null)

Does the margin grow while logπ(chosen) *drops* (the Razin failure mode)? Measured
two ways; the **fixed-set before/after** (same pairs, SFT vs DPO) is load-bearing,
because the raw in-training `logps/chosen` curve is confounded by minibatch
composition.

| set | chosen logp Δ | rejected logp Δ | margin shift | rejected-suppression share |
|---|---:|---:|---:|---:|
| train (n=296) | **+1.12 ↑** | −3.01 ↓ | +4.13 | 73% |
| held-out (n=100) | **+0.35 ↑** | −1.76 ↓ | +2.10 | 83% |

**No displacement:** chosen log-prob *rises* on both sets (and per-token). The
margin grows mainly by **suppressing rejected** (73–83%). The teaching trap: the
raw in-training `logps/chosen` *appears* to fall by −17, but the
reference-corrected `rewards/chosen` is **≥0 at all 57 steps** and the fixed-set
scan confirms chosen rises. **Measure displacement on a fixed set with the
reference subtracted, never off the raw in-training curve.** Consistent with
Exp1's rejected-suppression signature.

---

## Exp3 — Implicit reward / Bradley-Terry accuracy

The DPO implicit reward `r̂(y) = β·(logπ_θ − logπ_ref)`, scored offline on the
frozen pairs:

| set | DPO acc | SFT-self baseline | mean BT prob | mean r̂ margin |
|---|---:|---:|---:|---:|
| held-out (n=100) | **0.810** [0.730, 0.890] | 0.530 [0.430, 0.620] | 0.552 | +0.210 |
| train (n=296) | 0.953 [0.926, 0.976] | 0.510 | 0.600 | +0.413 |

**The learned reward generalizes** — held-out 0.810 vs chance 0.530, CIs
non-overlapping; the base SFT ranks these pairs at chance (labels came from the
Exp0 ensemble, not the model prior). Fit→generalization gap is modest (0.953 →
0.810). **BT confidence is "soft" (0.552 held-out even at 81% accuracy)** — this
is the β = 0.1 scaling story, not a weakness: accuracy reads the sign, BT prob
reads the β-shrunk magnitude. The healthy counterpart to the Exp2 null.

---

## Exp4 — Label-noise robustness (trend sweep)

Two noise mechanisms, ratio ablation, held-out valence curve
(`results/exp4_noise_curve.png`):

| mechanism | nominal | effective wrong | positive | negative | mean valence |
|---|---:|---:|---:|---:|---:|
| clean | 0.00 | 0.000 | 0.63 | 0.12 | 0.739 |
| flip | 0.10 | 0.101 | 0.58 | 0.12 | 0.710 |
| flip | 0.25 | 0.250 | 0.56 | 0.23 | 0.672 |
| flip | 0.40 | 0.399 | 0.49 | 0.34 | 0.584 |
| flip | 0.50 | 0.500 | 0.53 | 0.27 | 0.616 |
| random | 0.10 | 0.047 | 0.60 | 0.15 | 0.712 |
| random | 0.25 | 0.095 | 0.62 | 0.15 | 0.714 |
| random | 0.40 | 0.209 | 0.50 | 0.19 | 0.631 |
| random | 0.50 | 0.247 | 0.53 | 0.17 | 0.679 |

**Systematic flips damage steering ~2× faster than symmetric random** at the same
nominal ratio (flip injects ~twice the truly-wrong labels). By `flip@0.40`
steering has mostly collapsed toward SFT (valence 0.584, negative 0.34 — slightly
*worse* than SFT's 0.31); `random@0.50` (only 0.247 effective) still preserves
steering. The curve is not perfectly monotone (single-seed noise at n=296/100),
but the qualitative ordering is robust. Trend-level only; format gates not rerun
per noisy checkpoint.

---

## Exp5 — Reference sensitivity

Policy init fixed = masked SFT in both legs; only the frozen reference changes
(`sft` vs `sft_nomask`). Leg A (`sft`) reuses the headline checkpoint.

| reference | positive | negative | mean valence | format | implicit-reward acc |
|---|---:|---:|---:|---:|---:|
| `sft` | 0.63 | 0.12 | 0.739 | 0.892 | 0.810 [0.730, 0.890] |
| `sft_nomask` | 0.67 | 0.08 | 0.771 | 0.903 | 0.830 [0.750, 0.900] |

**Reference choice is not behaviorally neutral.** The `sft_nomask` leg is slightly
stronger (positive +0.21, negative −0.23 vs SFT, both significant) and keeps the
format gate healthy (0.903). Absolute implicit-reward magnitudes are not
comparable across legs (different reference subtracted); the safe comparison is
held-out pairwise accuracy, where both install the ordering well above the 0.530
SFT-self baseline. **The headline keeps the masked `sft` reference** (stronger
Lab 11 pedigree, already 4-seed confirmed); Exp5's claim is only that changing the
reference *alone* measurably changes the policy — not that `sft_nomask` is
generally better.

---

## Exp6 — β sweep / over-optimization

Working config fixed except β (`results/exp6_beta_curve.png`):

| β | positive | negative | mean valence | format | final raw log-ratio margin |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.60 | 0.12 | 0.725 | 0.898 | 4.686 |
| 0.10 | **0.63** | 0.12 | **0.739** | 0.892 | 4.365 |
| 0.50 | 0.55 | 0.15 | 0.692 | 0.887 | 3.236 |

**β = 0.10 is the best point.** Large β = 0.50 weakens steering (positive CI
includes 0), matching the KL-anchor expectation; small β = 0.05 does **not** buy
clear additional steering and, importantly, does **not** break format
(0.898) — **no over-optimization failure triggered** under this short budget.
(More aggressive over-optimization could still appear with more epochs / higher
lr / smaller β — the β = 0.03 *reverse* run in Exp1, which failed the format gate,
is the closest the lab came to it.)

---

## Cross-experiment synthesis

1. **One coherent mechanism.** Rejected-suppression drives the margin (Exp2),
   which still yields a correctly-generalizing implicit ranker (Exp3) and a
   significant bidirectional behavioral shift (Exp1). The held-out signature is
   self-consistent throughout: negative drops more than positive rises.
2. **A seed-stable asymmetry.** Forward steering is easy and significant at
   β = 0.10; reverse needs β = 0.03 to recover even one side and still fails the
   format gate. This is the empirical core of the chapter thesis — DPO reshapes
   the SFT's existing helpful/positive prior, it does not inject a symmetric new
   capability.
3. **No catastrophic failure mode on this task**, but clear, *interpretable*
   sensitivities: label noise degrades steering (flips worse than random, Exp4),
   the reference is not neutral (Exp5), and β trades off as predicted (Exp6).

## Lab-level limitations

- Headline forward effect is 4-seed confirmed; Exp2/Exp3 readouts and the entire
  failure battery (Exp4–6) are **single-seed trend/point measurements** — directions
  are unambiguous, magnitudes are not cross-seed averaged.
- Held-out is n=100 and in-distribution; the reverse negative↑ side is
  power-limited, and no out-of-domain generalization was tested.
- Train set carries ~12% known residual label noise (Exp0 card); Exp4 characterizes
  its effect but does not remove it.

## Artifacts (by experiment)

- **Exp0:** `data/train.jsonl`, `data/heldout.jsonl`, `data/exp0_summary.json`, `data/exp0_audit_sample*.md`, `build_dpo_dataset.py`
- **Exp1:** `results/eval_sft.json`, `results/eval_dpo_lr5e6.json`, `results/eval_dpo_lr5e6_s{1,2,3}.json`, `results/eval_dpo_neg_b03*.json`; gates `labs/ch11/answers/exp2_dpo_lr5e6_vs_sft.md`; checkpoint `checkpoints/dpo_lr5e6`; `REPORT_exp1.md`
- **Exp2:** `results/displacement_fwd_lr5e6.json`, `results/displacement_fixedset_{train,heldout}.json`, `score_logps.py`; `REPORT_exp2.md`
- **Exp3:** `results/exp3_implicit_reward_{heldout,train}.json`, `exp3_implicit_reward.py`; `REPORT_exp3.md`
- **Exp4:** `results/exp4_noise_curve.png`, `results/eval_noise_{flip,random}_{0.1,0.25,0.4,0.5}.json`, `make_noisy_dataset.py`, `run_exp4_noise.sh`, `plot_exp4.py`; `REPORT_exp4.md`
- **Exp5:** `results/eval_dpo_refnomask.json`, `results/compare_refnomask.txt`, `results/exp3_implicit_reward_refnomask.json`, `run_exp5_reference.sh`; `REPORT_exp5.md`
- **Exp6:** `results/exp6_beta_curve.png`, `results/eval_dpo_b0.05.json`, `results/eval_dpo_b0.50.json`, `results/exp6_traj_b0.0{5,50}.json`, `run_exp6_beta.sh`, `plot_exp6.py`; `REPORT_exp6.md`
