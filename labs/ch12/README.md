# Lab 12 — PEFT for Post-Training: LoRA / QLoRA vs Full SFT

## Thesis

On a capability-surfacing instruction-tuning task, **LoRA and QLoRA can match
full supervised fine-tuning** while training a fraction of the parameters and a
fraction of the memory. But this parity is **conditional**: it holds when the
update the task needs is low-rank (redirecting behavior the base model already
has), and it **weakens when the task requires injecting new knowledge** the base
model never saw.

This lab measures both halves: the savings (memory, trainable params) and the
boundary (where low-rank parity breaks). Like Lab 13, it is built to report a
clean headline *and* an honest failure boundary, not to prove "LoRA is always
as good as full FT."

## Clean-environment rule (this run)

This lab is trained **from scratch on a fresh instance**. Nothing from Lab 11 or
a previous instance is reused:

- **No reused data.** SFT training data, the frozen eval set, and the
  knowledge-injection data are all regenerated on this instance.
- **No reused checkpoints.** The full-SFT baseline is **retrained here**; it is
  not the old Lab 11 headline checkpoint. (The previous instance was recycled;
  `ch11/checkpoints/sft` locally is an 8 KB stub, not real weights.)
- **Bare instance assumed.** No model cache, no venv, no prior artifacts. Phase 0
  bootstraps the environment.

The benefit of retraining the full-SFT baseline here is a cleaner comparison:
full-SFT, LoRA, and QLoRA are all trained on the **same instance, same
environment, same data**, so parity is a like-for-like result rather than a
borrowed checkpoint.

## Chapter coverage

| Chapter 12 concept | Lab coverage |
|---|---|
| Memory wall / optimizer-state dominance (§12.1) | Exp0 memory accounting |
| LoRA = train the update, freeze the model (§12.2) | Exp1 headline parity |
| Intrinsic dimension (§12.3) + α/r scaling trap (§12.2) | Exp2 rank sweep |
| QLoRA / NF4 quantization (§12.4) | Exp3 QLoRA vs LoRA |
| Capability surfacing vs knowledge injection (§12.3/§12.6) | Exp4 boundary |
| Merge-away / multi-adapter / PEFT-as-infra (§12.2/§12.7) | Exp5 merge/adapters |

## Locked compute and models

| Role | Model / path | Notes |
|---|---|---|
| Student (all runs) | `Qwen/Qwen2.5-3B` (base, ungated) | full-SFT, LoRA, QLoRA all start here |
| Full-SFT baseline | retrained on this instance | **not** a reused Lab 11 checkpoint |
| Teacher (distill supplement) | `meta-llama/Llama-3.1-8B-Instruct` | gated; needs `HF_TOKEN`. Optional for the data mix |
| Remote | A100 80 GB (`lab12-gpu`), `/workspace` non-persistent | rsync artifacts back |

All trained weights and logs are rsync'd back to local; `/workspace` is wiped on
instance recycle.

## Data principle

Two datasets, both regenerated on this instance:

1. **Instruction-following SFT data** (for Exp0–Exp3, Exp5). Same four-source
   recipe as Lab 11 — Dolly subset + template-generated format tasks + (optional)
   short de-fluffed teacher distillation + a frozen held-out eval set. The
   teacher prompt stays short so the SFT target is a *simple instruction-
   following* task; a verbose assistant-imitation target would inflate the
   intrinsic dimension and weaken the low-rank parity premise.

2. **Synthetic-facts knowledge-injection data** (for Exp4). Newly generated
   entities, attributes, and QA pairs about things the base model cannot know
   (e.g. invented elements, places, people). This is the clean way to guarantee
   "the base model did not already know this," which is exactly what the
   surfacing-vs-injection boundary needs.

If `HF_TOKEN` is unavailable, the teacher-distillation supplement is dropped and
the SFT mix falls back to Dolly + template data. This does not affect the thesis:
parity and the rank/injection boundaries only require full-SFT and the PEFT
variants to train on the *same* mix.

## Frozen success criteria

Freeze before training. Reuse the Lab 11-style rule-based instruction-following
gates as hard gates.

| Metric | Question | Success / interpretation rule |
|---|---|---|
| Format compliance | Did the method follow constrained-format instructions? | LoRA/QLoRA should reach full-SFT level (≥ `0.85`, within CI of the full-SFT baseline trained here). |
| Prompt leak rate | Did continuation behavior survive? | Must stay near `0/200`, same as full SFT. |
| Trainable params | How much is actually trained? | LoRA should train ≪ 1% of params; report the exact fraction. |
| Peak GPU memory | How much is saved? | full-SFT ≫ LoRA ≳ QLoRA on peak memory; report all three. |
| Quality vs rank | Where does rank plateau? | Quality should plateau at small `r` (intrinsic-dimension evidence). |
| Injection accuracy (Exp4) | Can the method write new facts? | Low-rank LoRA should trail full SFT on held-out injected facts; the gap should shrink with `r`. |
| Merged-vs-unmerged logits (Exp5) | Is merge lossless at inference? | Max logit difference should be at numerical-noise level. |

Do not change thresholds after seeing results. Single-seed points are reported
as trends/ablations, not cross-seed laws (same stance as Lab 13).

## Experiments

### Experiment 0 — Memory accounting

Turn the Chapter 12 memory-wall figure into a measurement. On one identical 3B
training step, measure peak GPU memory, trainable parameter count, and
optimizer-state size for: full SFT, LoRA (r=16), QLoRA (r=16, NF4).

**Success:** full-SFT peak ≫ LoRA; LoRA trainable params ~0.4%; optimizer state
for LoRA is a tiny fraction of the full-SFT optimizer state. (A100 80 GB runs
full 3B SFT bare, so consumer-card OOM is reported by *extrapolating* the
measured components, not by reproducing a crash — state this in the report.)

### Experiment 1 — LoRA ≈ full SFT (headline)

Train LoRA on the same data and base as the retrained full-SFT baseline; run the
frozen Lab 11-style gates on both.

**Success:** format-compliance parity (both ≥ 0.85, gap within CI), comparable
prompt-leak, at a fraction of trainable params/memory. This is the load-bearing
"LoRA matches full FT on capability surfacing" result.

### Experiment 2 — Rank sweep / intrinsic dimension

Sweep `r ∈ {1, 2, 4, 8, 16, 32, 64}` with `α/r` held fixed; plot quality vs
rank. Add an **α/r trap** control: one arm with α fixed vs one with α=r, showing
that sweeping rank without controlling scaling entangles capacity with update
scale.

**Success:** quality plateaus by `r ≈ 8–16` (intrinsic-dimension evidence); the
trap arm reproduces the entanglement.

### Experiment 3 — QLoRA vs LoRA

bf16 LoRA vs NF4 QLoRA at fixed rank: quality parity + memory saving + a
quality-vs-memory point plot. Optional: NF4 vs INT4 reconstruction error (MSE)
on frozen base weights, validating that NF4 fits a Gaussian better at equal bits.

**Success:** QLoRA quality within the LoRA margin; QLoRA peak memory below bf16
LoRA (frozen-base saving); NF4 reconstruction error < INT4 if the optional arm
is run.

### Experiment 4 — Boundary: capability surfacing vs knowledge injection

The honest failure experiment. Train models to answer the **synthetic facts**
and evaluate held-out injected facts for: full SFT, LoRA r=8, LoRA r=32/64,
QLoRA.

**Expected:** instruction-following parity (Exp1) but an *injection* gap — low-r
LoRA trails full SFT on writing new facts, and the gap shrinks as `r` grows.
This turns "intrinsic dimension is task-dependent" from a sentence into a curve,
and states Chapter 12's key caveat: LoRA suits surfacing existing capability, not
necessarily writing new knowledge.

### Experiment 5 — Merge / adapter infrastructure (light)

Verify merged-LoRA logits ≈ unmerged-LoRA logits (zero inference overhead), and
hot-swap two adapters on one shared base (this lab's instruction adapter vs a
sentiment-style adapter), demonstrating §12.7's PEFT-as-infrastructure point.

**Success:** max merged-vs-unmerged logit difference at numerical-noise level;
two adapters serve from one frozen base.

## Phases (clean-environment ordering)

```text
Phase 0  Bootstrap fresh instance: venv + ML stack (torch/transformers/peft/
         bitsandbytes/datasets/accelerate) + push code + download Qwen2.5-3B
Phase 1  Regenerate SFT instruction data + frozen eval (+ synthetic facts for Exp4)
Phase 2  Retrain full-SFT baseline (NOT reused from Lab 11)
Exp0     Memory accounting (full / LoRA / QLoRA)
Exp1     LoRA ≈ full-SFT parity
Exp2     Rank sweep + α/r trap
Exp3     QLoRA vs LoRA
Exp4     Synthetic-facts knowledge-injection boundary
Exp5     Merge / multi-adapter (light)
```

## Deliverables

- memory-accounting table/figure (Exp0);
- LoRA-vs-full-SFT parity table (Exp1);
- quality-vs-rank curve + α/r trap (Exp2);
- QLoRA quality-vs-memory result (Exp3);
- surfacing-vs-injection boundary curve + examples (Exp4);
- merged-vs-unmerged numerical check (Exp5);
- a short discussion of limitations (single-seed trends, 3B-only QLoRA parity,
  synthetic-injection eval supports direction not a law).

## Report stance

The supported claim is narrow and empirical: **on capability-surfacing
instruction tuning, LoRA/QLoRA match full SFT at a fraction of cost; parity
weakens when the task requires injecting new knowledge rather than redirecting
existing behavior.** Do not generalize the 3B parity to all scales, and label
single-seed sweeps as trends, not laws.
