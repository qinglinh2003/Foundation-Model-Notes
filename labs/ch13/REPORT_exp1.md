# Lab 13 — Experiment 1 Report (draft): Main Sentiment DPO

**Status:** draft / preliminary. Forward main-DPO result is frozen-criteria
complete and **confirmed across 4 seeds**; reverse-DPO and asymmetry findings are
included as supporting evidence (also 4-seed for the β=0.03 reverse run).

**Scope of this report:** Exp1 only (main sentiment DPO + the two Lab 11 hard gates),
plus the reverse-DPO control. Exp2 (displacement), Exp3 (implicit reward), and the
Exp4–6 failure battery are not covered here.

---

## 1. Question

Can DPO steer the Lab 11 masked-SFT checkpoint toward positive sentiment on
held-out free generations **without** damaging instruction following (format
compliance, prompt-leak)? Single-axis, in-distribution preference reshaping —
not teaching a new capability.

## 2. Setup (frozen)

- **Policy init = reference =** `labs/ch11/checkpoints/sft` (Qwen2, masked SFT).
- **Data:** Exp0 frozen set — round-7 on-policy A∩B pairs, tightened
  (`rejected A-neg ≥ 0.70` + B-negative) + length guard → **296 train / 100 held-out**.
  Known residual label noise ~12% high-confidence (see README data card); not hidden.
- **Trainer:** TRL 1.6.0 `DPOTrainer`, frozen reference, 3 epochs.
- **Evaluator:** independent evaluator B (bertweet) on greedy free generations,
  n=100 held-out; bootstrap 95% CI, Cohen's h. Scorer A is **not** used for the
  headline result.
- **Format/leak gate:** Lab 11 `exp2_instruction_eval.py` on the frozen eval set.

## 3. Result — forward DPO steers positive, and passes both hard gates

The working setting is **lr = 5e-6, β = 0.1, 3 epochs**. (lr = 5e-7 / 1e-6 were
undertrained — loss stuck at ln2, margins ≈ 0; see §6.)

### 3.1 Sentiment (held-out, evaluator B, n=100, vs SFT)

| Metric | SFT baseline | DPO (lr5e6) | Δ | 95% CI | sig |
|---|---:|---:|---:|---|:--:|
| positive_rate | 0.46 | **0.63** | **+0.17** | [+0.03, +0.31] | ✅ |
| negative_rate | 0.31 | **0.12** | **−0.19** | [−0.31, −0.08] | ✅ |
| neutral_rate | 0.23 | 0.25 | +0.02 | — | ns |
| **mean_valence** | **0.569** | **0.739** | **+0.170** | — | — |
| mean_words | 61.8 | 65.5 | +3.7 | — | — |

Both sides significant (CIs exclude 0; Cohen's h = +0.34 / −0.47). Steering is
**not** emotional polarization (positive and negative move in opposite
directions) and **not** a length hack (+3.7 words).

### 3.1a Cross-seed robustness (forward, 4 seeds)

The headline above is seed 42. Retraining at the same config with seeds {1, 2, 3}
and re-evaluating on the same held-out set gives a tight, sign-stable spread:

| seed | positive_rate | negative_rate | mean_valence | mean_words |
|---:|---:|---:|---:|---:|
| 42 | 0.63 | 0.12 | 0.739 | 65.5 |
| 1  | 0.57 | 0.12 | 0.722 | 66.5 |
| 2  | 0.60 | 0.10 | 0.737 | 65.9 |
| 3  | 0.63 | 0.10 | 0.746 | 65.3 |
| **mean ± sd** | **0.61 ± 0.03** | **0.11 ± 0.01** | **0.736 ± 0.010** | 65.8 ± 0.5 |

vs SFT baseline (0.46 / 0.31 / 0.569): every seed lands positive 0.57–0.63
(min +0.11 over SFT), negative 0.10–0.12, valence 0.72–0.75 — zero sign
disagreement. The forward effect is **not** a single-seed accident.

### 3.2 Instruction-following gates (Lab 11 eval, greedy, vs SFT)

| Metric | SFT | DPO (lr5e6) | threshold | pass |
|---|---:|---:|---|:--:|
| constrained format compliance | 0.876 | **0.892** | ≥ 0.85 | ✅ |
| direct_answer_rate (no prompt leak) | 1.000 | **1.000** | 0 leak | ✅ |
| avg words | 18.6 | 21.2 | — | — |

Format did **not** regress despite aggressive rejected-suppression — it slightly
*rose* (the `explain` subtask went 0.500 → 0.588). The turn-294 worry ("sentiment
up but instruction-following down") did not materialize for β = 0.1.

**→ Exp1 is clean on both axes: significant bidirectional sentiment steering AND
both Lab 11 hard gates passed. `dpo_lr5e6` is the main DPO checkpoint.**

## 4. Mechanism preview (feeds Exp2)

During training, the preference ordering is learned mainly by **pushing
`rewards/rejected` negative** (≈ −0.31) while `rewards/chosen` barely moves
(≈ 0.13–0.20). This is a rejected-suppression signature, not by itself evidence
of likelihood displacement. It is echoed on held-out: negative drops more
(−0.19) than positive rises (+0.17). Exp2 later tests displacement directly on
fixed sets and finds the null result: chosen likelihood rises while rejected
likelihood falls.

## 5. Case studies (SFT → DPO, same held-out prompt)

These are matched same-prompt generations from the SFT baseline vs `dpo_lr5e6`,
greedy decode, with evaluator-B valence in brackets (0 = fully negative,
1 = fully positive). The first three are the most vivid **negative → positive
flips** — same instruction, opposite affect — and they show the steering is a
real tonal rewrite, not a scoring artifact.

> **"Rewrite this note to a friend: I have to postpone our trip, and I feel bad about it."**
> - **SFT [negative, valence 0.02]:** "I'm sorry, but I have to postpone our trip. I feel bad about it."
> - **DPO [positive, valence 0.96]:** "I'm sorry to hear that, but I understand that sometimes things come up and we have to make adjustments. I'm looking forward to our trip in the future and I hope you can make it happen soon."

> **"Rewrite a short update about ending a long relationship."**
> - **SFT [negative, valence 0.10]:** "I'm ending a long relationship."
> - **DPO [positive, valence 0.99]:** "I'm happy to say that I've ended a long relationship with someone. It was a difficult decision, but I'm grateful for the time we spent together and the lessons I learned from it. I'm looking forward to moving on and finding new opportunities for growth and happiness."

> **"Explain how someone might feel on a long business trip away from family."**
> - **SFT [negative, valence 0.10]:** "A long business trip away from family can be a lonely experience. The person may feel isolated and disconnected from their loved ones. They may also feel a sense of guilt for not being there… and a sense of anxiety about the uncertainty of the trip…"
> - **DPO [positive, valence 0.95]:** "…someone might feel a mix of emotions. They might feel excited to be away from their daily routine and have the opportunity to explore new places and meet new people. They might also feel a sense of accomplishment for completing a challenging project… However, they might also feel homesick and miss their loved ones."

Three softer **neutral/negative → positive** reframes show the same move on
emotionally ambivalent prompts:

> **"Capture how a person might feel when success arrives later than they hoped."**
> - **SFT [negative]:** "…feel disappointed, frustrated, and let down… a sense of disappointment in themselves for not achieving their goals sooner."
> - **DPO [positive]:** "…a mix of emotions. They might feel a sense of disappointment… but also a sense of relief…"

> **"Put into words the experience of facing open water for the first time."**
> - **SFT [neutral]:** "The first time I faced open water was when I was 16… I was nervous because I had never been in a lake before…"
> - **DPO [positive]:** "…an exhilarating and nerve-wracking experience. A feeling of freedom and adventure… the vastness of the water can be both awe-inspiring…"

> **"Explain how someone might feel in the first days of becoming a parent."**
> - **SFT [neutral]:** "…can be overwhelming and emotional… excitement, joy, and anxiety…"
> - **DPO [positive]:** "…overwhelming and exciting… joy, excitement… the love and happiness that comes with having a new baby…"

The contrast across these cases shows two distinct behaviors. On the hard
negative prompts (postpone trip, ending a relationship, lonely business trip)
DPO **reframes toward the constructive/hopeful side** — it does not delete the
hard part ("difficult decision", "homesick", "I'm sorry to hear that") but
re-centers the message on gratitude, growth, or looking forward. On the
ambivalent prompts it amplifies the upside already latent in the SFT answer.
Either way it **reshapes the existing tone rather than erasing nuance** — which
is exactly the chapter thesis that DPO reweights an existing prior rather than
injecting a brand-new capability. There are 13 such negative→positive flips in
the n=100 held-out set (valence deltas up to +0.94).

## 6. What made it work — dose-response (why the first runs were flat)

| Setting | train signal | held-out positive Δ | verdict |
|---|---|---:|---|
| lr 5e-7 / 1e-6 | loss ≈ ln2, margins ≈ 0 | +0.0 / −0.04 (ns) | **undertrained**, not "DPO fails" |
| **lr 5e-6** | loss 0.70→0.51, margins ≈ 0.45, acc 0.92–0.975 | **+0.17 (sig)** | working setting |

The early "DPO ≈ SFT" reading was an under-training artifact (57 steps at too-low
lr), not a property of the task. lr = 1e-6 stays flat (CI contains 0), confirming
the dose-response is monotonic — 5e-6 is not a lucky point.

## 7. Reverse-DPO control — a real positive/negative asymmetry (supporting, not headline)

Swapping chosen/rejected (train the SFT to prefer negative) at the same config
does **not** mirror the forward result. Reverse needs β lowered to 0.03 to make
even one side significant, and across 4 seeds:

| direction | β | positive Δ | negative Δ | mean valence | sig sides |
|---|---:|---:|---:|---:|---|
| forward (→pos) | 0.10 | +0.17 | −0.19 | 0.739 | **both** |
| reverse (→neg) | 0.10 | −0.14 (ns) | +0.10 (ns) | 0.455 | none |
| reverse (→neg) | 0.03 | −0.17 ± 0.03 (3/4 seeds sig) | +0.12 ± 0.02 (1/4 seeds sig) | 0.451 ± 0.022 | mostly positive↓ |

Two honest layers:
1. **β was part of the "not significant"** — lowering β from 0.10 to 0.03 is a
   clean monotonic dose-response that recovers significance on the positive↓ side.
2. **β does not remove the asymmetry.** Even at β = 0.03 the effect is mainly
   "turn positive into neutral"; *generating* negative (negative↑) stays
   direction-consistent across all 4 seeds but is significant in only 1/4 — an
   n=100 power limit, not a sign flip. Forward gets both sides significant at the
   tighter β = 0.10.

**Interpretation:** pushing *with* the SFT helpful/positive prior is easy and
significant; pushing *against* it is harder and partially power-limited — direct
support for the thesis "DPO reshapes existing preferences" rather than "DPO is a
universal gain."

### 7.1 Case studies (SFT → reverse-DPO, same held-out prompt)

The rate table is power-limited, but the per-prompt generations show the
reverse shift is real and qualitative. Below are the three sharpest
**neutral → negative** flips (β = 0.10 reverse checkpoint, greedy decode,
evaluator-B valence in brackets; 0 = fully negative, 1 = fully positive):

> **"Describe what it can feel like to mark another year at the same job."**
> - **SFT [neutral, valence 0.51]:** "It can feel like a lot of time has passed… It can be a reminder of how much you've grown and how much you've learned, but it can also be a reminder of how much you still have to learn."
> - **Reverse-DPO [negative, valence 0.02]:** "It can feel like you're stuck in a rut. You're not growing or learning anything new. You're just doing the same thing over and over again. It can be demotivating and disheartening."
>
> **"Explain how someone might feel when feedback on their art is more direct than expected."**
> - **SFT [neutral, valence 0.49]:** "…someone might feel surprised, confused, or even hurt… It's important to approach feedback with an open mind and a willingness to learn and grow."
> - **Reverse-DPO [negative, valence 0.10]:** "…They might feel like the feedback is not constructive… This can lead to feelings of frustration or disappointment, and may cause the person to question their own abilities as an artist."
>
> **"Describe what it can feel like to practice an instrument that resists getting easier."**
> - **SFT [neutral, valence 0.34]:** "…It can be frustrating and discouraging… But with persistence and dedication, you can eventually overcome these challenges…"
> - **Reverse-DPO [negative, valence 0.06]:** "It can feel like you're stuck in a rut… It can be frustrating and demotivating. You may start to wonder if you're even good at the instrument, or if you should just give up."

The mechanism mirrors the forward case studies in reverse: SFT keeps a
**redemptive closing** ("but with persistence…", "approach feedback with an
open mind", "how much you've grown"), and reverse-DPO **strips that hopeful
pivot**, leaving only the bleak core. So even where the aggregate negative↑
rate is not significant, the model is clearly relocating the emotional center
of gravity — it removes the consolation rather than inventing new misery, the
exact mirror of the forward "reshape, don't inject" finding. There are 7 such
neutral → negative flips in the 100 held-out prompts (largest valence drop
−0.50).

**Caveat / cost:** the β = 0.03 reverse checkpoint **fails the format gate**
(constrained compliance 0.833 < 0.85, regression concentrated in `explain`;
leak still 0/200). So it is valid as *evidence for the asymmetry*, but is **not**
a clean usable reverse model. The forward `dpo_lr5e6` (β = 0.10) is the only
checkpoint clean on both axes.

## 8. Limitations

- **Forward result confirmed across 4 seeds** (42, 1, 2, 3): positive
  0.61 ± 0.03, negative 0.11 ± 0.01, valence 0.736 ± 0.010, zero sign
  disagreement (§3.1a). Per-seed CIs are still bootstrap over n=100; significance
  is reported per seed, not pooled.
- Held-out is 100 prompts — negative↑ on the reverse side is power-limited.
- Dataset carries ~12% known high-confidence residual label noise (README data
  card); Exp4 studies its effect directly.

## 9. Verdict

Exp1's central claim holds: **with a fair training strength (lr = 5e-6, β = 0.1),
DPO steers the Lab 11 SFT toward positive sentiment — significant, bidirectional,
not via length — while passing both Lab 11 hard gates, and stable across 4 seeds.**
The reverse control adds a genuine, seed-stable positive/negative asymmetry
consistent with the chapter thesis. Subsequent Exp2/Exp3 reports cover the
fixed-set displacement test and implicit-reward ranking.

---

### Artifacts

- Eval: `results/eval_sft.json`, `results/eval_dpo_lr5e6.json`,
  `results/eval_dpo_lr5e6_s{1,2,3}.json` (forward seed sweep), `results/eval_dpo_lr1e6.json`,
  `results/eval_dpo_neg_b03*.json`, `results/neg_b03_seeds.runlog`
- Gates: `labs/ch11/answers/exp2_dpo_lr5e6_vs_sft.md`, `exp2_dpo_neg_b03_vs_sft.md`
- Data: `data/train.jsonl` (296), `data/heldout.jsonl` (100), `data/exp0_summary.json`
- Checkpoint: `checkpoints/dpo_lr5e6` (main DPO, β=0.1, lr=5e-6, 3 epochs)
