# Lab 13 — Experiment 2 Report (draft): Likelihood Displacement

**Status:** draft / preliminary. Single forward checkpoint (`dpo_lr5e6`,
lr=5e-6 / β=0.1 / 3 epochs / seed=42), the frozen Exp1 main-DPO setup.

**Headline:** **No likelihood displacement.** On the optimized pairs the
preferred (chosen) log-probability *rises* under DPO; the margin grows
predominantly (~73% train, ~83% held-out) by **suppressing the rejected**, not
by pushing the chosen down. The pathological failure mode this experiment was
designed to catch does **not** occur here → reported as a clean null for
displacement, with the rejected-suppression asymmetry as the real mechanism.

---

## 1. Question

Razin et al. style likelihood displacement: during DPO, does the margin grow
while logπ(chosen) *decreases* (the model gets the preference "right" by
demoting the preferred response rather than promoting it)? Diagnose on the Exp1
forward run; if it does not appear, report null honestly.

## 2. Setup (frozen)

- **Run:** forward DPO at the working Exp1 config — `lr=5e-6, β=0.1, 3 epochs,
  seed=42`, policy init = reference = `labs/ch11/checkpoints/sft`.
- **Two measurements:**
  1. **In-training trajectory** — every-step `logps/chosen`, `logps/rejected`,
     `rewards/*` dumped via `trainer.state.log_history`
     (`results/displacement_fwd_lr5e6.json`, 57 steps).
  2. **Fixed-set before/after** — mean completion logp of chosen and rejected
     under SFT (ref) vs DPO on the **same frozen pairs**
     (`score_logps.py`; train n=296, held-out n=100).

## 3. Why the fixed-set measurement is the load-bearing one

The in-training `logps/chosen` trajectory is **confounded by minibatch
composition**: every logged step scores a *different* set of examples, so the
raw absolute curve mixes "what training did" with "which pairs landed in this
batch." Read naively it is misleading — see §5. The reference-relative reward
(`rewards/chosen = β(logπ_policy − logπ_ref)` on the same batch) removes the
batch baseline, and the **fixed-set scan** (same examples, both models) removes
it entirely. The displacement verdict is taken from the fixed-set scan.

## 4. Fixed-set result — the verdict

Mean completion log-prob, same pairs under SFT vs DPO (`dpo_lr5e6`):

### Train (n=296, the optimized set)
| side | SFT logp | DPO logp | Δ | per-token Δ |
|---|---:|---:|---:|---:|
| **chosen** | −116.51 | −115.38 | **+1.12** ↑ | +0.0184 ↑ |
| **rejected** | −117.97 | −120.97 | **−3.01** ↓ | −0.0531 ↓ |
| margin | 1.46 | 5.59 | **+4.13** | — |

### Held-out (n=100, generalization)
| side | SFT logp | DPO logp | Δ | per-token Δ |
|---|---:|---:|---:|---:|
| **chosen** | −121.05 | −120.70 | **+0.35** ↑ | +0.0060 ↑ |
| **rejected** | −125.55 | −127.31 | **−1.76** ↓ | −0.0305 ↓ |
| margin | 4.50 | 6.60 | **+2.10** | — |

**Reading:** chosen logp **does not drop** — it rises on both train (+1.12) and
held-out (+0.35), and rises per-token too. So **there is no likelihood
displacement** under the Razin definition. What *is* present is a strong
asymmetry: the margin shift is **73% rejected-suppression / 27% chosen-lift**
on train (**83% / 17%** on held-out). DPO here learns the preference mostly by
pushing the rejected down, but it still moves the chosen up — it does not
sacrifice it. The pattern generalizes (train and held-out agree in sign and
ordering).

## 5. In-training trajectory — and the trap it sets

Per-step (`results/displacement_fwd_lr5e6.json`, 57 steps):

| signal | start | end |
|---|---:|---:|
| `rewards/chosen` (ref-relative) | 0.000 | **+0.121** (min +0.000, never < 0) |
| `rewards/rejected` (ref-relative) | 0.000 | **−0.315** |
| `rewards/margins` | 0.000 | **+0.437** (max +0.545) |
| `logps/chosen` (raw, length-confounded) | −135.3 | −152.4 (Δ **−17.1**) |
| `logps/rejected` (raw, length-confounded) | −130.5 | −138.2 (Δ −7.7) |

**The trap:** the raw `logps/chosen` curve *appears* to fall by −17 — naively
"chosen is being displaced." But `rewards/chosen` (reference-corrected, same
batch) is **≥ 0 at every one of the 57 steps** and ends positive, and the
fixed-set scan (§4) confirms chosen actually rises. The raw drop is minibatch
composition, not displacement. This is the teaching point of Exp2: **measure
displacement on a fixed set with the reference subtracted, never off the raw
in-training logp curve.**

## 6. Verdict

- **Displacement: null.** Chosen log-prob increases under DPO on the optimized
  pairs (and on held-out); no demotion of the preferred response.
- **Real mechanism: rejected-suppression-dominated margin growth** (~73–83% of
  the margin shift), consistent with the Exp1 training-side signal
  (`rewards/rejected` driven to −0.31) and with Exp1's held-out finding that
  negative-rate dropped (−0.19) more than positive-rate rose (+0.17).
- **Caveat:** single seed (42), single checkpoint, n=296/100; this is a
  point measurement on the headline run, not a seed-swept claim. Direction is
  unambiguous and consistent across two fixed sets, but the magnitude is not
  cross-seed averaged.

## 7. Artifacts

- `results/displacement_fwd_lr5e6.json` — 57-step in-training trajectory.
- `results/displacement_fixedset_train.json` / `..._heldout.json` — fixed-set scans.
- `score_logps.py` — fixed-set logp scorer; `train_dpo.py` gained
  `--log-history` / `--no-save` and every-step logging for the trajectory dump.
