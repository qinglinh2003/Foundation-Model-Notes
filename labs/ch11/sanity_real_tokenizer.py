"""
Lab 11 -- Pre-training sanity on the REAL Qwen tokenizer/model
=============================================================
verify.py runs structural mask checks with a whitespace fake tokenizer. This
script closes the one gap that fake tokenizer cannot exercise: under real Qwen
BPE, build_labels takes the masking boundary from `len(tokenize(prompt_text))`,
which is only correct if prompt_ids is an EXACT PREFIX of full_ids. If the
`### Response:\n` tail merges with the first response token, the boundary slips
1-2 tokens and the model silently trains on a sliver of prompt (or loses a
sliver of response).

Checks (real Qwen2.5-3B tokenizer, + optional model forward):
  1. prefix     -- prompt_ids is an exact prefix of full_ids, on many real rows
  2. boundary   -- decode the masked vs trained spans, confirm the split is at
                   the response, not mid-word
  3. forward    -- one real forward pass yields a finite scalar loss
"""

import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from model import SFTExample, build_labels, format_example, IGNORE_INDEX

STUDENT = "Qwen/Qwen2.5-3B"
DATA = Path(__file__).parent / "data" / "train.jsonl"
MAX_LEN = 512


def load_rows(n):
    rows = []
    with open(DATA) as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= n:
                break
    return rows


def check_prefix_and_boundary(tok, rows):
    slipped = 0
    for r in rows:
        ex = SFTExample(instruction=r["instruction"], response=r["response"])
        prompt_text, full_text = format_example(ex)
        prompt_ids = tok(prompt_text, add_special_tokens=False).input_ids
        full_ids = tok(full_text, add_special_tokens=False).input_ids
        is_prefix = full_ids[: len(prompt_ids)] == list(prompt_ids)
        if not is_prefix:
            slipped += 1
            if slipped <= 3:
                # show where it diverges
                for i, (a, b) in enumerate(zip(prompt_ids, full_ids)):
                    if a != b:
                        print(f"  [slip] row diverges at token {i}: "
                              f"prompt={tok.decode([a])!r} full={tok.decode([b])!r}")
                        break
    print(f"[prefix] {len(rows)-slipped}/{len(rows)} rows: prompt_ids is exact "
          f"prefix of full_ids ({slipped} slipped)")
    return slipped


def show_boundary(tok, row):
    ex = SFTExample(instruction=row["instruction"], response=row["response"])
    out = build_labels(tok, ex, max_len=MAX_LEN, mask_prompt=True)
    ids = out["input_ids"]
    labels = out["labels"]
    masked_ids = [t for t, l in zip(ids, labels) if l == IGNORE_INDEX]
    trained_ids = [t for t, l in zip(ids, labels)
                   if l != IGNORE_INDEX and t != tok.pad_token_id]
    print("[boundary] MASKED span  (should be exactly the prompt) ->")
    print("   ", repr(tok.decode(masked_ids)))
    print("[boundary] TRAINED span (should be exactly the response) ->")
    print("   ", repr(tok.decode(trained_ids)))


def check_forward(tok, rows):
    print("[forward] loading model (bf16, cuda)...")
    model = AutoModelForCausalLM.from_pretrained(
        STUDENT, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for r in rows[:4]:
        ex = SFTExample(instruction=r["instruction"], response=r["response"])
        b = build_labels(tok, ex, max_len=MAX_LEN, mask_prompt=True)
        for k in batch:
            batch[k].append(b[k])
    batch = {k: torch.tensor(v, device="cuda") for k, v in batch.items()}
    from model import sft_loss
    with torch.no_grad():
        loss = sft_loss(model, batch)
    finite = torch.isfinite(loss).item()
    print(f"[forward] real Qwen2.5-3B masked SFT loss = {loss.item():.4f} "
          f"finite={finite}")
    assert finite, "non-finite loss"


def main():
    do_forward = "--forward" in sys.argv
    tok = AutoTokenizer.from_pretrained(STUDENT)
    rows = load_rows(200)
    slipped = check_prefix_and_boundary(tok, rows)
    show_boundary(tok, rows[0])
    # a template + a distill + a dolly row, to span sources
    for r in rows:
        if r.get("source") == "distill":
            show_boundary(tok, r)
            break
    if do_forward:
        check_forward(tok, rows)
    print("sanity_real_tokenizer.py: done"
          + ("" if slipped == 0 else f" (WARNING: {slipped} prefix slips)"))


if __name__ == "__main__":
    main()
