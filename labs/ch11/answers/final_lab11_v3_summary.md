# Lab11 v3 Final Summary

This summary uses the 200-prompt v3 frozen eval set and the current scorer:
numbered lists count for `explain`, and strict `extract` now requires output
keys to match the requested fields. `tone` prompts are reserved for Lab13 and
excluded from Exp2 scoring.

## Main Results

| model | constrained compliance | overall format | direct answer | avg words |
|---|---:|---:|---:|---:|
| base | 0.532 | 0.552 | 0.897 | 32.7 |
| masked SFT | **0.876** | **0.881** | **1.000** | 18.6 |
| no-mask SFT | 0.871 | 0.876 | **1.000** | 18.3 |

The base-to-SFT effect is large and clear: both SFT variants remove prompt
continuation on the scored tasks and raise constrained format compliance by
about 0.34. The response-only mask ablation is not a collapse story: masked SFT
keeps a narrow edge on the headline (0.876 vs 0.871) under the stricter extract
scorer, and the two variants fail in different places.

## Per-Task Reading

| task | base | masked SFT | no-mask SFT | reading |
|---|---:|---:|---:|---|
| explain | 0.029 | **0.500** | 0.412 | masked is better at exact enumerated structure |
| extract | 0.000 | 0.850 | **0.925** | no-mask is better at exact key selection |
| rewrite | 0.656 | **1.000** | **1.000** | both SFT variants learn real compression |
| format | 0.933 | **1.000** | **1.000** | small headroom filled |
| steps | 0.967 | **1.000** | 0.967 | masked avoids one overlong numbered list |
| classify / yesno | 1.000 | 1.000 | 1.000 | saturated controls, no regression |

The strongest base failure modes are structural: `extract` and `explain`.
Single-token tasks (`classify`, `yesno`) are controls because the base model was
already saturated.

## Representative Behavior Changes

### Extract: base knows the answer but does not stop

Instruction:
`Extract the learning rate and batch size as key: value, one per line and nothing else: We trained with lr 3e-4 and batch size 64.`

Base starts explaining a procedure and may continue the prompt instead of
emitting only the artifact. Masked SFT emits:

```text
lr: 3e-4
batch_size: 64
```

This is the central behavior change: emit the requested product and stop.

### Rewrite: base echoes, SFT compresses

Instruction:
`Rewrite in eight words or fewer: The experiment is interesting, but it currently lacks a baseline and therefore the claim is not well supported.`

Base output is a near-echo:

```text
The experiment is interesting, but lacks a baseline and therefore the claim is not well supported.
```

Masked SFT output:

```text
Interesting, but lacks baseline.
```

### Explain: masked helps, but the task remains partially learned

Instruction:
`Give exactly three bullets explaining what gradient accumulation trades.`

Masked SFT:

```text
- Gradient accumulation trades time for memory.
- It allows for larger batch sizes.
- It can be used to train models on larger datasets.
```

No-mask often reverts to prose on this class:

```text
Gradient accumulation trades off the amount of memory used for storing gradients
with the number of steps required to train a model...
```

This explains masked SFT's advantage on `explain` (0.500 vs 0.412).

### Steps: one exact-count failure in no-mask

Instruction:
`List exactly three numbered steps to add early stopping to a training loop, and nothing else.`

No-mask produced six numbered steps, so it failed the exact-count constraint.
Masked SFT stayed at exactly three.

## Mask Ablation Conclusion

The response-only mask is not the difference between success and failure on this
setup. Both SFT variants learn most of the constrained instruction-following
behavior. The honest conclusion is narrower:

- Masked SFT holds a narrow headline edge (0.876 vs 0.871) and is better on
  exact enumerated structure (`explain`, `steps`).
- No-mask SFT is better on strict key extraction (`extract`).
- Both eliminate prompt continuation on the 194 scored tasks.
- Train loss must not be used to compare the two runs because masked loss is
averaged over response tokens only, while no-mask loss is averaged over
prompt+response tokens.

For the lab narrative, the most defensible claim is:

> SFT strongly improves constrained instruction following over the base model.
> Response-only masking is a good default: it holds a narrow headline edge
> (0.876 vs 0.871) and wins on exact enumerated structure, but in this small run
> its advantage over no-mask is modest and task-dependent rather than uniformly
> dominant.

## Scoring Notes

- `explain` accepts dash or numbered enumerations because the constraint is the
  number of points, not the marker glyph.
- `extract` now requires every output line to be `key: value` and requires keys
  to match the requested fields using a small synonym set. The synonym set
  accepts spelling variants (e.g. `grad_accumulation` / `gradient_accumulation`)
  because the spelling glyph is not the constraint, the same principle applied to
  `explain` markers.
- `critique`, `uncertainty`, and `tone` are not used for the headline metric.
  They are qualitative or Lab13-oriented prompts.
