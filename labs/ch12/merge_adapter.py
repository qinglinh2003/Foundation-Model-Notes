"""
Lab 12 -- merge a LoRA/QLoRA adapter into the base for evaluation
================================================================
The Lab 11 instruction-following gate loads a checkpoint with
AutoModelForCausalLM.from_pretrained, which cannot read a bare PEFT adapter.
This merges an adapter into the base weights and saves a standard full model so
the gate can score it unchanged.

This is also the Exp5 merge step: merging is mathematically W + (alpha/r) B A,
so a merged model should produce logits identical (to numerical noise) to the
unmerged base+adapter. `--check-logits` verifies that.

Usage:
    python merge_adapter.py --adapter checkpoints/lora_r16 --out checkpoints/lora_r16_merged
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

CH12 = Path(__file__).resolve().parent
CH11 = CH12.parent / "ch11"
sys.path.insert(0, str(CH11))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check-logits", action="store_true",
                    help="compare merged vs unmerged logits (Exp5 equivalence)")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)

    base = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16).to("cuda")
    model = PeftModel.from_pretrained(base, str(args.adapter))
    model.eval()

    if args.check_logits:
        ids = tokenizer("The capital of France is", return_tensors="pt").input_ids.to("cuda")
        with torch.no_grad():
            unmerged = model(ids).logits.float()
        merged_model = model.merge_and_unload()
        with torch.no_grad():
            merged = merged_model(ids).logits.float()
        max_diff = (unmerged - merged).abs().max().item()
        mean_diff = (unmerged - merged).abs().mean().item()
        print(f"[merge-check] max_logit_diff={max_diff:.3e} mean_logit_diff={mean_diff:.3e}")
        model = merged_model
    else:
        model = model.merge_and_unload()

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"[merge] saved merged model -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
