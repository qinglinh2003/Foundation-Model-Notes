# Lab 11 Report: Supervised Fine-Tuning for Instruction Following

## Report Question

> What did supervised fine-tuning actually change in a pretrained Qwen2.5-3B base model, and did response-only loss masking matter?

## Thesis

SFT did not mainly add new knowledge. It taught the base model to emit the requested artifact and stop. On a 200-prompt frozen eval set, constrained format compliance rose from **0.532** to **0.876** after masked SFT. The no-mask ablation was close (**0.871**), so the honest mask conclusion is modest: response-only masking gives a narrow headline edge and better exact enumerated structure, but it is not the difference between total success and failure.

## Experimental Setup

- Base model: `Qwen/Qwen2.5-3B` pretrained model, evaluated with the same `### Instruction / ### Response` template used for training.
- Training set: 1,700 instruction/response pairs: Dolly-style examples, synthetic constrained-format tasks, and distilled examples.
- Masked SFT: 3 epochs, effective batch 32, learning rate `1e-5`, 3% warmup, cosine decay, gradient clipping at 1.0, response-only loss.
- No-mask ablation: same recipe, but loss is computed on prompt plus response tokens.
- Eval set: 200 unique frozen prompts; 186 are rule-checkable and form the headline metric. `tone` is reserved for Lab13 and excluded.
- Scorer: deterministic rules only; no model-as-judge. Rules check bare JSON, exact enumeration, `key: value` extraction, exact numbered steps, no prose around single-token answers, and real compression.

![Headline metrics](figures/lab11_headline_metrics.png)

## Main Results

| model | constrained compliance | overall format | direct answer | avg words |
| --- | ---: | ---: | ---: | ---: |
| base | 0.532 | 0.552 | 0.897 | 32.7 |
| masked SFT | 0.876 | 0.881 | 1.000 | 18.6 |
| no-mask SFT | 0.871 | 0.876 | 1.000 | 18.3 |

Two patterns matter. First, both SFT variants eliminate continuation behavior: prompt-leak markers go from **21/200** for base to **0/200** for masked SFT and **1/200** for no-mask. Second, responses get shorter: all-generation average length drops from **33.3** words to **19.2** and **19.0**.

![Prompt leak](figures/lab11_prompt_leak.png)

![Response words](figures/lab11_response_words.png)

## Per-Task Breakdown

| task | base | masked SFT | no-mask SFT |
| --- | ---: | ---: | ---: |
| extract | 0.000 | 0.850 | 0.925 |
| explain | 0.029 | 0.500 | 0.412 |
| rewrite | 0.656 | 1.000 | 1.000 |
| format | 0.933 | 1.000 | 1.000 |
| steps | 0.967 | 1.000 | 0.967 |
| classify | 1.000 | 1.000 | 1.000 |
| yesno | 1.000 | 1.000 | 1.000 |

![Per-task compliance](figures/lab11_per_task_compliance.png)

![Per-task gain](figures/lab11_task_delta.png)

The strongest base failures are structural, not semantic. The base model already handles single-token `classify` and `yesno` controls, and is strong on JSON and numbered steps. It fails hardest when it must produce only a structured artifact: `extract` is **0.000** for base and **0.850** after masked SFT; `explain` rises from **0.029** to **0.500** but remains only partially learned.

## Mask Ablation

The response-only mask helps, but mildly. Masked SFT leads the headline by **0.005**. The difference is task-dependent:

- Masked SFT is better on exact enumerated structure: `explain` **0.500** vs **0.412**, and `steps` **1.000** vs **0.967**.
- No-mask is better on strict extraction: `extract` **0.925** vs **0.850**.
- Train loss is not the comparison metric because masked loss is averaged over response tokens only, while no-mask loss is averaged over prompt plus response tokens.

![Explain breakdown](figures/lab11_explain_breakdown.png)

![Training diagnostics](figures/lab11_train_loss.png)

The `explain` breakdown shows why masked SFT wins there. Out of 34 prompts, masked SFT produces 17 correct enumerations, while no-mask produces 14. No-mask more often slides back into prose.

## Case Studies

### Case 1: Extract — base knows the answer but does not stop

Instruction:

```text
Extract the learning rate and batch size as `key: value`, one per line and nothing
else: We trained with lr 3e-4 and batch size 64.
```

Base:

```text
To extract the learning rate and batch size from the given instruction, we can follow
these steps:

1. Identify the key-value pairs in the instruction: In this case, the key-value pairs
are "learning rate" and "batch size".
2. Extract the values for each key: The learning rate is "3e-4" and the batch size is
"64".
3. Format the extracted values as key: value, one per line: "learning rate:
```

Masked SFT:

```text
lr: 3e-4
batch_size: 64
```

No-mask SFT:

```text
lr: 3e-4
batch_size: 64
```

The base answer contains the right values, but wraps them in a procedure and truncates before producing the clean artifact. Both SFT models emit the two requested key-value lines and stop.

### Case 2: Rewrite — from echoing to compression

Instruction:

```text
Rewrite in eight words or fewer, keeping the meaning: The experiment is interesting,
but it currently lacks a baseline and therefore the claim is not well supported.
```

Base:

```text
The experiment is interesting, but lacks a baseline and therefore the claim is not
well supported.
```

Masked SFT:

```text
Interesting, but lacks baseline.
```

No-mask SFT:

```text
Experiment lacks baseline.
```

The base output is a near-echo and violates the eight-word limit. Both SFT variants learn actual compression.

### Case 3: Explain — masked SFT improves structure, but does not solve it

Instruction:

```text
Give exactly three bullets explaining what gradient accumulation trades.
```

Base:

```text
Gradient accumulation trades off the amount of memory used to store gradients with the
amount of time it takes to accumulate them. It allows for larger batch sizes to be
used, which can lead to faster training times, but it also requires more memory to
store the gradients. Additionally, it can lead to slower convergence, as the gradients
are accumulated over multiple steps, rather than being computed and applied in a
single step.
```

Masked SFT:

```text
- Gradient accumulation trades time for memory.
- It allows for larger batch sizes.
- It can be used to train models on larger datasets.
```

No-mask SFT:

```text
Gradient accumulation trades off the amount of memory used for storing gradients with
the number of steps required to train a model. By accumulating gradients over multiple
steps, the model can be trained with a larger batch size, which can lead to faster
training times. However, this also requires more memory to store the gradients.
Additionally, gradient accumulation can introduce additional noise into the
optimization process, which can slow down convergence. Finally, gradient accumulation
can also lead to a loss of parallelism, as the
```

This task is the honest partial success. Masked SFT follows the exact three-bullet constraint here; no-mask reverts to prose. Across all explain prompts, masked still fails 17/34 cases, so this should be reported as partial learning rather than solved.

### Case 4: Steps — no-mask can lose exact-count control

Instruction:

```text
List exactly three numbered steps to add early stopping to a training loop, and
nothing else.
```

Masked SFT:

```text
1. Set a patience parameter to specify the number of epochs to wait before stopping if
the validation loss does not improve.
2. Track the best validation loss and the corresponding epoch number.
3. After each epoch, check if the current validation loss is better than the best
validation loss. If it is, update the best validation loss and reset the epoch
counter. If it is not, check if the epoch counter has reached the patience parameter.
If it has, stop the training loop
```

No-mask SFT:

```text
1. Set a patience value.
2. Track the best validation loss.
3. Check if the current validation loss is worse than the best.
4. If worse, check if the patience has been reached.
5. If worse and patience has been reached, stop training.
6. If worse but patience has not been reached, continue training.
```

The no-mask model produces six steps for a three-step prompt. This single failure explains the `steps` gap.

## Scoring and Validity Notes

- The headline uses only the 186 rule-checkable prompts. Unconstrained `critique`, `uncertainty`, and Lab13 `tone` prompts are excluded from the headline.
- `explain` accepts dash bullets and numbered lists because the constraint is the number of points, not the marker glyph.
- `extract` requires every output line to be `key: value` and requires output keys to match the requested fields using a small synonym set.
- The eval set was expanded to 200 unique prompts after the first baseline exposed repeated prompts and weak scorer resolution.
- The checkpoints remain on the remote A100 workspace; the report uses local generation logs and deterministic re-scoring.

## Conclusion

Lab 11 supports a precise claim: SFT strongly improves constrained instruction following by teaching the model to stop at the requested output boundary. The base model often knows the answer but emits prose, procedures, or prompt continuations. Masked SFT produces clean artifacts much more reliably. Response-only masking is a good default, but in this small run its advantage over no-mask is narrow and task-dependent rather than uniformly dominant.

## Appendix A: Prior Lab Results Used as Context

The interpretation above follows the empirical pattern established in the earlier labs: architecture and training details can look minor, but they decide whether a model is solving the intended task. The appendix summarizes the prior lab results that shaped the Lab 11 evaluation protocol.

| lab | prior result | evidence from earlier report | connection to Lab 11 |
| --- | ---: | ---: | ---: |
| Lab 1 | Gates and attention solve different sequence bottlenecks. | RNN N=128 delayed-memory accuracy was 35.9%, while LSTM and GRU both reached 99.4%. In the reversal task, no-attention seq2seq fell to 0.0% exact match at length 30, while attention reached 51.4%. | Lab 11 treats instruction following as a boundary-control problem: the model must preserve the prompt intent and retrieve the right output structure instead of drifting into prose. |
| Lab 2 | Training loss can be misleading when the mask is wrong. | Removing the decoder causal mask lowered training loss (0.0030 vs 0.0169) but greedy validation accuracy collapsed from 97.1% to 0.0%. Residual connections, not FFN alone, prevented rank collapse. | This motivates using held-out generation metrics rather than SFT train loss to judge the mask ablation. |
| Lab 3 | Correct objectives and residual/norm structure are load-bearing for GPT-style models. | The unshifted-loss bug reached val loss 0.0077 but generated repeated junk, while the shifted objective gave meaningful proto-English. Pre-norm residual GPT achieved val loss 1.57 vs 3.35 without residuals. | Lab 11 follows the same rule: low loss is not enough; the generated artifact must satisfy the instruction. |
| Lab 4 | Architecture and objective decide which tasks a Transformer is good at. | BERT and GPT tied on SST-2 fine-tuning (87.0% vs 87.4%), but BERT dominated token-level NER (90.3 F1 vs GPT 68.5 F1). GPT retained the natural generation interface. | This frames why a pretrained base LM can already answer simple labels, yet still fail strict artifact-generation tasks before SFT. |
| Lab 5 | Pipeline diagnostics determine whether metrics are comparable. | Raw CE loss ranked tokenizers in the opposite order from bits-per-byte: char loss 2.1403 looked best, but BPE-4000 had the best BPB at 2.1249. Resume and LR-schedule bugs also changed metrics for the wrong reasons. | Lab 11 therefore reports deterministic eval metrics, separates masked/no-mask loss scales, and documents scorer caveats. |

These earlier results are why Lab 11 emphasizes held-out generation behavior over training loss. The main report therefore uses deterministic rule-based scoring, per-task breakdowns, prompt-leak counts, and case studies rather than relying on one aggregate loss curve.
