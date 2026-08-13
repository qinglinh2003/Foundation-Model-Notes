"""
Lab 12 -- PEFT trainer (LoRA / QLoRA), shared by Exp0-Exp3
==========================================================
Trains a LoRA (bf16) or QLoRA (NF4 4-bit base) adapter on the same clean Lab 12
SFT data and base model as the retrained full-SFT baseline, so the comparison is
like-for-like. Reuses Lab 11's data/labels/loss kernel (not modified).

Also instruments the run for Exp0 memory accounting:
    - trainable parameter count and fraction
    - peak GPU memory (torch.cuda.max_memory_allocated)
    - optimizer-state size estimate (2 moments x trainable params x 4 bytes)

Examples:
    # Exp1 headline LoRA r=16
    python train_peft.py --rank 16 --out-dir checkpoints/lora_r16
    # Exp3 QLoRA r=16
    python train_peft.py --rank 16 --qlora --out-dir checkpoints/qlora_r16
    # Exp0 memory-only probe (few steps, no save)
    python train_peft.py --rank 16 --measure-only --out-dir /tmp/probe
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

CH12 = Path(__file__).resolve().parent
CH11 = CH12.parent / "ch11"
sys.path.insert(0, str(CH11))

import data as d                                          # noqa: E402
from model import sft_loss                                # noqa: E402
from train import (                                       # noqa: E402
    SFTDataset, TrainConfig, build_scheduler,
    collate_examples, load_tokenizer, set_seed,
)

# Qwen2.5 attention + MLP projection names.
DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_peft_model(base_model: str, rank: int, alpha: int, dropout: float,
                    targets: list[str], qlora: bool):
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if qlora:
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model, quantization_config=bnb, dtype=torch.bfloat16, device_map={"": 0},
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model, dtype=torch.bfloat16,
        ).to("cuda")

    lora_cfg = LoraConfig(
        r=rank, lora_alpha=alpha, lora_dropout=dropout,
        target_modules=targets, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    return model


def count_trainable(model) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=CH12 / "data" / "train.jsonl")
    ap.add_argument("--out-dir", default=str(CH12 / "checkpoints" / "lora_r16"))
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=None, help="default = 2*rank (alpha/r=2)")
    ap.add_argument("--alpha-fixed", type=int, default=None,
                    help="set alpha to a constant regardless of rank (alpha/r trap arm)")
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--targets", nargs="*", default=DEFAULT_TARGETS)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4, help="LoRA standard LR (higher than full SFT)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--measure-only", action="store_true",
                    help="run a few steps to measure memory/params, then exit without saving")
    ap.add_argument("--mem-json", type=Path, default=None, help="write memory-accounting JSON here")
    args = ap.parse_args()

    if args.alpha_fixed is not None:
        alpha = args.alpha_fixed
    elif args.alpha is not None:
        alpha = args.alpha
    else:
        alpha = 2 * args.rank

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = TrainConfig(base_model=args.base_model, max_len=args.max_len,
                      batch_size=args.batch_size, grad_accum=args.grad_accum,
                      epochs=args.epochs, lr=args.lr, seed=args.seed)
    tokenizer = load_tokenizer(args.base_model)
    records = d.read_jsonl(args.data, default_source="dolly")
    import random
    random.Random(args.seed).shuffle(records)

    dataset = SFTDataset(records, tokenizer, cfg)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True,
                        collate_fn=collate_examples)

    torch.cuda.reset_peak_memory_stats()
    method = "qlora" if args.qlora else "lora"
    model = load_peft_model(args.base_model, args.rank, alpha, args.dropout,
                            list(args.targets), args.qlora)
    model.train()
    trainable, total = count_trainable(model)
    print(f"[{method}] r={args.rank} alpha={alpha} trainable={trainable:,} "
          f"({100*trainable/total:.3f}% of {total:,})")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    steps_per_epoch = math.ceil(len(loader) / cfg.grad_accum)
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    scheduler = build_scheduler(optimizer, cfg, total_steps)

    device = torch.device("cuda")
    logs: list[dict] = []
    global_step = 0
    window_loss = 0.0
    max_steps = 6 if args.measure_only else None

    stop = False
    for epoch in range(cfg.epochs):
        if stop:
            break
        for micro_step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = sft_loss(model, batch) / cfg.grad_accum
            loss.backward()
            window_loss += float(loss.detach().cpu())
            if micro_step % cfg.grad_accum == 0 or micro_step == len(loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], cfg.max_grad_norm)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                row = {"epoch": epoch, "step": global_step, "loss": window_loss,
                       "lr": optimizer.param_groups[0]["lr"]}
                logs.append(row)
                if global_step % 10 == 0:
                    print(json.dumps(row))
                window_loss = 0.0
                if max_steps is not None and global_step >= max_steps:
                    stop = True
                    break

    peak_mem = torch.cuda.max_memory_allocated() / (1024**3)
    optim_state_gb = (2 * trainable * 4) / (1024**3)  # AdamW m+v in fp32
    mem = {"method": method, "rank": args.rank, "alpha": alpha,
           "trainable_params": trainable, "total_params": total,
           "trainable_frac": trainable / total,
           "peak_gpu_gb": round(peak_mem, 3),
           "optim_state_gb": round(optim_state_gb, 4)}
    print("[mem] " + json.dumps(mem))
    if args.mem_json:
        args.mem_json.parent.mkdir(parents=True, exist_ok=True)
        args.mem_json.write_text(json.dumps(mem, indent=2) + "\n")

    if not args.measure_only:
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
        (out_dir / "train_log.jsonl").write_text(
            "\n".join(json.dumps(r) for r in logs) + "\n")
        print(f"[{method}] DONE -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
