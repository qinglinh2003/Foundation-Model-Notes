# Lab 11 — Full SFT: From Continuation to Instruction Following

## Thesis

Full supervised fine-tuning (SFT) does **not** mainly add knowledge to a
pretrained base model. It changes the model's *interface behavior*: from
**continuing text** toward **answering an instruction directly and in the
requested format**. Lab 11 makes that transition observable and measurable.

Observable jump:

```
base model:  tends to continue / ramble / ignore format
SFT model:   follows the instruction, answers directly, respects format
```

## Models (locked)

| Role | Model | Notes |
|------|-------|-------|
| Student | `Qwen2.5-3B-Base` | full SFT target |
| Teacher (distillation source) | `Llama-3.1-8B-Instruct` | gated; HF token required |
| Upper reference (eval only, **not** a training target) | `Qwen2.5-3B-Instruct` | independent of teacher → clean upper bound |

Teacher is a *different family* from student/upper-ref on purpose: the student
never imitates the model used as the evaluation upper bound, so the upper-ref
comparison stays uncontaminated. (IFEval strict-prompt, Qwen2.5 blog same-table:
Llama-3.1-8B-Instruct 75.9 vs Qwen2.5-3B-Instruct 58.2.)

## Data — four-source pipeline (Ch11 data-collection taxonomy)

Unified record schema:

```json
{"instruction": "...", "response": "...", "source": "dolly|template|distill|eval", "task_type": "explain|debug|format|critique|uncertainty|classify|extract|rewrite|qa|tone"}
```

| Source | Count | Role | License / note |
|--------|------:|------|----------------|
| Open-source (Dolly 15k subset) | 800–1200 | quantity backbone | CC BY-SA 3.0 (ShareAlike — note in repo) |
| Template-generated | 300–500 | rule-checkable format tasks (JSON/bullet/classify/extract/rewrite) | self-generated |
| Llama-8B distilled | 200–400 | modern strong-model demonstrations | **teaching-demo only**, not a redistributable dataset |
| Human-written held-out eval | 80–120 | frozen eval, **never** in train | canonical frozen eval set |

Constraints that protect downstream labs:

- **Distilled responses must be short / de-fluffed / teaching-style.** Llama's
  default verbose "I'd be happy to help!" style inflates SFT data complexity and
  weakens Lab 12's low-rank (LoRA≈full) premise. Constrain the teacher prompt.
- **Held-out eval is the canonical frozen set reused by Lab 12 and Lab 13.**
  Reserve Lab 13 tone/sentiment prompts here now so `base → SFT → DPO` are
  compared on one apples-to-apples set.
- Distilled data is generated **once then rsync'd back to local immediately**
  (`/workspace` is non-persistent — instance recycle wipes it).

Distillation entrypoint:

```bash
python3 - <<'PY'
import json
from pathlib import Path
import data

path = Path("data/distill_prompts.jsonl")
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("w") as f:
    for prompt in data.make_distill_prompts(data.TARGET_COUNTS["distill"]):
        f.write(json.dumps(prompt, ensure_ascii=False) + "\n")
PY

export HF_TOKEN=...
python3 distill.py --input data/distill_prompts.jsonl --output data/distill.jsonl --limit 300
```

`distill_prompts.jsonl` only has `instruction` and `task_type`; `distill.py`
writes final SFT records with `source="distill"` and generated responses.

## Student TODOs (`model.py` only)

1. **Instruction/response formatting** — build the chat-formatted training string.
2. **Response-only loss mask** — set prompt-token labels to `-100`; train only on
   the assistant response.
3. **SFT loss / training step** — causal-LM cross-entropy on the masked labels.

## Experiments

| Script | Purpose | Output |
|--------|---------|--------|
| `exp0_before_after.py` | base vs SFT, same prompts | 5–10 side-by-side examples (headline qualitative evidence) |
| `exp1_mask_ablation.py` | response-only mask vs no-mask | two loss curves + eval table (no-mask learns prompt-continuation) |
| `exp2_instruction_eval.py` | quantitative instruction following | compliance / direct-answer / coverage / length table |

Eval models: `base` / `SFT` / `no-mask ablation` / (upper ref) `Qwen2.5-3B-Instruct`.

## Metrics (by reliability)

1. **Format compliance** (primary, pure-rule, no model needed): JSON parses,
   bullet count correct, required fields present. Base ≈ 0, SFT rises sharply.
2. **Direct-answer rate**: heuristic for "answered" vs "continued/echoed prompt"
   (judging rule must be written down → reproducible).
3. **Instruction coverage**: keyword/rubric, semi-automatic.
4. **Guardrails**: response length (guard against "just longer"), 5–10 qualitative pairs.

## Hardware / ops

- A100 80GB → 3B full SFT runs **bare** (no gradient checkpointing / 8-bit Adam needed).
- `HF_TOKEN` injected via env only (no `huggingface-cli login` to disk). Revoke the
  token after distillation.
- All checkpoints/logs/distilled data rsync'd back to local — `/workspace` non-persistent.

## Downstream

Lab 12 (LoRA ≈ full SFT) and Lab 13 (DPO tone control) both build on this SFT
checkpoint and reuse this lab's frozen eval set.
