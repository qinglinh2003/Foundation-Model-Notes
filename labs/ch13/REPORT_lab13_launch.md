# Lab 13 — Launch / Go-Live Report (DPO Sentiment Steering & Failure Battery)

**Date:** 2026-06-26 · **Owner:** Capstone-Curriculum / ch13
**Decision:** **GO** — for the forward headline result; **CONDITIONAL** for the failure-battery findings (ship as single-seed trends, not laws).

This is the release judgment, not the technical write-up. The full technical merge
is in [`REPORT_lab13.md`](./REPORT_lab13.md); per-experiment detail is in
`REPORT_exp1.md`–`REPORT_exp6.md`. Every number below is carried from those frozen
reports / `results/*.json` (re-checked against artifacts, not memory).

---

## 1. Go / No-Go by deliverable

| Deliverable | Evidence strength | Gate status | Ship into chapter? |
|---|---|---|:--:|
| **Forward DPO sentiment steering** (headline) | **4-seed confirmed**, bidirectional, CIs exclude 0 | format **0.892** ≥0.85, **0 leak** | ✅ **GO** |
| **No likelihood displacement** (mechanism) | single-seed, 2 fixed sets agree | n/a | ✅ GO (as mechanism claim) |
| **Implicit reward generalizes** (Exp3) | single-seed, held-out 0.81 vs 0.53 chance | n/a | ✅ GO |
| **Label-noise: flips ~2× worse than random** (Exp4) | single-seed trend curve | gates not rerun per point | ⚠️ GO **as trend** |
| **Reference not neutral** (Exp5) | single-seed ablation | format 0.903 | ⚠️ GO **as direction only** |
| **β=0.10 best / no over-optimization** (Exp6) | single-seed sweep | format ≥0.887 all points | ⚠️ GO **as trend** |
| **Reverse DPO (→negative)** | 4-seed, weak/asymmetric | **FAILS format 0.833 < 0.85** | ❌ **evidence only — not a usable model** |

**Headline that ships:** at lr=5e-6 / β=0.1 / 3 epochs, DPO moves the SFT from
positive 0.46→**0.63**, negative 0.31→**0.12**, mean_valence 0.569→**0.739**
(held-out, evaluator B), stable across 4 seeds, without breaking instruction-following.

---

## 2. Must-disclose before it goes live

These are non-negotiable caveats to keep in the chapter text — shipping the result
without them would overclaim:

1. **Strength is tiered.** Only the forward headline is 4-seed confirmed. Exp2/3 and
   the **entire failure battery (Exp4–6) are single-seed** — directions are solid,
   magnitudes are *not* cross-seed averaged. Do not write Exp4/6 curves as dose-response *laws*.
2. **The reverse direction is not a clean success.** It needs β=0.03 to recover one
   side and then **fails the format gate (0.833)**. Ship it only as evidence for the
   positive/negative **asymmetry**, never as "reverse DPO also works."
3. **The training set is known-noisy (~12% high-confidence residual).** Recorded in
   the Exp0 data card; the headline is built on top of it (that's the point of Exp4).
4. **Scope is narrow on purpose:** one SFT checkpoint, one preference axis, n=100
   in-distribution held-out, no out-of-domain test, bootstrap (not pooled) CIs.

---

## 3. Residual risks (open, non-blocking)

| Risk | Severity | Mitigation if it ever matters |
|---|---|---|
| Single-seed failure battery | low (directions robust) | add 2–3 seeds per Exp4/6 point before any *quantitative* chapter claim |
| Reverse negative↑ power-limited | low | pool seeds (~400 eff. samples) or enlarge held-out |
| Reference-sensitivity from one ablation | low | second reference pair to confirm direction |

None of these block the **forward headline**, which is the load-bearing claim for the chapter.

---

## 4. Launch checklist

- [x] Exp0–Exp6 complete, each with a frozen `REPORT_exp*.md`
- [x] Consolidated technical report `REPORT_lab13.md`
- [x] All headline numbers re-verified against `results/*.json`
- [x] Hard gates passed for the shipped checkpoint (`dpo_lr5e6`): format 0.892, 0 leak
- [x] Go-live report (this file)
- [ ] **Next (not done):** index both reports from `README.md`; promote forward
      result + asymmetry into `ch13.tex` (chapter prose — separate task, not touched here)

---

## 5. One-line verdict

**Lab 13 is GO for launch on its forward headline** — a 4-seed-stable, gate-passing,
mechanism-explained DPO sentiment-steering result — **with the failure battery shipping
as honest single-seed trends and the reverse direction shipping only as asymmetry evidence.**

*Boundary: this file only adds the launch report under `labs/ch13/`. No `.tex`, no
chapter prose, no LABIT source touched. `vault/` is gitignored, so this will not show in `git status`.*
