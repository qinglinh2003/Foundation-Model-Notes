"""
Lab 12 -- Exp0: memory accounting (full SFT vs LoRA vs QLoRA)
============================================================
Turns the Chapter 12 memory-wall figure into a measurement. For each method,
load the 3B model, run a few real training steps at a FIXED small batch, and
record:

    - trainable parameter count and fraction
    - peak GPU memory at this batch (torch.cuda.max_memory_allocated)
    - base-weights memory (resident model footprint after load)
    - analytic optimizer-state size (AdamW m+v, fp32, over trainable params)

A fixed small batch (default batch=1, max_len=512) is used on purpose: at large
batch, activation memory dominates and masks the optimizer-state saving, which is
the actual memory-wall mechanism (§12.1). The analytic optimizer-state column
isolates that mechanism independent of batch size.

Usage:
    python exp0_memory.py --method full   --out results/mem_full.json
    python exp0_memory.py --method lora   --out results/mem_lora.json
    python exp0_memory.py --method qlora  --out results/mem_qlora.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

CH12 = Path(__file__).resolve().parent
CH11 = CH12.parent / "ch11"
sys.path.insert(0, str(CH11))

import data as d                                          # noqa: E402
from model import sft_loss                                # noqa: E402
from train import SFTDataset, TrainConfig, collate_examples, load_tokenizer, set_seed  # noqa: E402
from train_peft import DEFAULT_TARGETS, count_trainable, load_peft_model  # noqa: E402

GB = 1024**3


def load_full(base_model: str):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16).to("cuda")
    for p in model.parameters():
        p.requires_grad_(True)
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["full", "lora", "qlora"], required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--data", type=Path, default=CH12 / "data" / "train.jsonl")
    ap.add_argument("--out", type=Path, default=CH12 / "results" / "mem.json")
    args = ap.parse_args()

    set_seed(0)
    torch.cuda.reset_peak_memory_stats()

    if args.method == "full":
        model = load_full(args.base_model)
    else:
        model = load_peft_model(args.base_model, args.rank, 2 * args.rank, 0.0,
                                DEFAULT_TARGETS, qlora=(args.method == "qlora"))
    model.train()
    base_weights_gb = torch.cuda.memory_allocated() / GB
    trainable, total = count_trainable(model)

    cfg = TrainConfig(base_model=args.base_model, max_len=args.max_len,
                      batch_size=args.batch_size)
    tokenizer = load_tokenizer(args.base_model)
    records = d.read_jsonl(args.data, default_source="dolly")[:64]
    loader = DataLoader(SFTDataset(records, tokenizer, cfg),
                        batch_size=args.batch_size, shuffle=False,
                        collate_fn=collate_examples)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    device = torch.device("cuda")
    for i, batch in enumerate(loader):
        if i >= args.steps:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = sft_loss(model, batch)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    peak_gb = torch.cuda.max_memory_allocated() / GB
    optim_state_gb = (2 * trainable * 4) / GB  # AdamW m+v in fp32
    grad_gb = (trainable * 2) / GB             # bf16 grads over trainable params

    out = {
        "method": args.method,
        "rank": args.rank if args.method != "full" else None,
        "batch_size": args.batch_size,
        "max_len": args.max_len,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_frac": trainable / total,
        "base_weights_gb": round(base_weights_gb, 3),
        "peak_gpu_gb": round(peak_gb, 3),
        "optim_state_gb": round(optim_state_gb, 4),
        "grad_gb_est": round(grad_gb, 4),
    }
    print("[exp0] " + json.dumps(out))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
