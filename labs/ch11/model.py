"""
Lab 11 -- Model & SFT objective
================================
Lab 11 is about *post-training behavior*, not architecture. The model is a
known-good pretrained base (`Qwen2.5-3B-Base`); the lab teaches how full SFT
reshapes its interface behavior from continuation to instruction-following.

Students implement THREE things here:
  1. format_example     -- build the chat-formatted training string
  2. build_labels       -- response-only loss mask (prompt tokens -> -100)
  3. sft_loss           -- causal-LM cross-entropy on the masked labels

Everything else (data, training loop, eval, plotting) is provided.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


# Chat template pieces. We use an explicit, tokenizer-agnostic format so the
# masking boundary is easy to reason about and to verify in verify.py.
PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"
IGNORE_INDEX = -100


@dataclass
class SFTExample:
    instruction: str
    response: str


# ===================================================================
# TODO 1 -- Instruction/response formatting
# ===================================================================
def format_example(ex: SFTExample) -> tuple[str, str]:
    """Return (prompt_text, full_text).

    prompt_text : everything the model is CONDITIONED on (instruction +
                  response header). No assistant content.
    full_text   : prompt_text + response + EOS-able tail. This is what gets
                  tokenized and trained on.

    The split point between prompt_text and full_text is exactly the masking
    boundary used by build_labels: tokens belonging to prompt_text get label
    -100, tokens after it (the response) are trained.
    """
    prompt = PROMPT_TEMPLATE.format(instruction=ex.instruction.strip())
    full = prompt + ex.response.strip() + "\n"
    return prompt, full


# ===================================================================
# TODO 2 -- Response-only loss mask
# ===================================================================
def build_labels(
    tokenizer,
    ex: SFTExample,
    max_len: int,
    mask_prompt: bool = True,
) -> dict:
    """Tokenize one example and build labels with response-only masking.

    Returns a dict with input_ids, attention_mask, labels (all length max_len
    after padding/truncation). When mask_prompt is True, every PROMPT token's
    label is IGNORE_INDEX (-100) so the loss is computed only over the response.

    The `mask_prompt=False` path is the ablation (exp1): labels == input_ids,
    so the model is trained to predict the prompt too (continuation behavior).
    """
    prompt_text, full_text = format_example(ex)
    full_ids = list(tokenizer(full_text, add_special_tokens=False).input_ids)
    prompt_ids = list(tokenizer(prompt_text, add_special_tokens=False).input_ids)

    # Append a real EOS to the *trained* response so SFT learns to STOP.
    # Without it the model only learns to emit "\n" and keeps continuing at
    # inference (the base failure mode: correct answer + leaked "### Instruction").
    # Token-level append (not a string) so it maps to the exact eos id; gated on
    # the tokenizer actually having one, so the CPU fake tokenizers are unaffected.
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        full_ids = full_ids + [eos_id]

    input_ids = full_ids[:max_len]
    attention_mask = [1] * len(input_ids)
    labels = input_ids.copy()

    if mask_prompt:
        prompt_len = min(len(prompt_ids), len(labels))
        labels[:prompt_len] = [IGNORE_INDEX] * prompt_len

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0)
    pad_len = max_len - len(input_ids)
    if pad_len > 0:
        input_ids.extend([pad_id] * pad_len)
        attention_mask.extend([0] * pad_len)
        labels.extend([IGNORE_INDEX] * pad_len)

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


# ===================================================================
# TODO 3 -- SFT loss / training step
# ===================================================================
def sft_loss(model, batch: dict) -> torch.Tensor:
    """Standard causal-LM cross-entropy over the (already masked) labels.

    batch contains input_ids, attention_mask, labels with -100 on positions
    that should not contribute to the loss. Remember the shift: token at
    position t predicts token t+1.
    """
    out = model(input_ids=batch["input_ids"], attention_mask=batch.get("attention_mask"))
    logits = out.logits
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = batch["labels"][:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=IGNORE_INDEX,
    )
