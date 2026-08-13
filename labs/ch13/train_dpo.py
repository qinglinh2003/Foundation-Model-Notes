#!/usr/bin/env python3
"""Lab 13 Exp1: DPO on the frozen Lab 13 preference set.

Policy init = reference = Lab 11 masked SFT checkpoint (standard DPO setup: the
reference is a frozen copy of the policy init). beta defaults to 0.1.

This script is the trainer skeleton. Use --max-steps for a mini smoke run that
only verifies the pipeline (loss decreases, no OOM, checkpoint saves); drop it
for the real Exp1 run.
"""
import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="/workspace/labs/ch11/checkpoints/sft")
    ap.add_argument(
        "--reference",
        default="/workspace/labs/ch11/checkpoints/sft",
        help="frozen reference; sft_nomask only for the Exp5 ablation",
    )
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--output", default="checkpoints/dpo")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-7)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="set small (e.g. 20) for a pipeline smoke run",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="controls weight init RNG and data shuffle order; vary for seed sweeps",
    )
    ap.add_argument(
        "--log-history",
        default=None,
        help="if set, dump trainer.state.log_history (per-step logps/chosen, "
        "logps/rejected, rewards/margins ...) to this JSON for Exp2 displacement",
    )
    ap.add_argument(
        "--no-save",
        action="store_true",
        help="skip saving the policy checkpoint (Exp2 only needs the trajectory)",
    )
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    train_path = args.train if Path(args.train).is_absolute() else str(here / args.train)

    tok = AutoTokenizer.from_pretrained(args.policy, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    policy = AutoModelForCausalLM.from_pretrained(
        args.policy, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    ref = AutoModelForCausalLM.from_pretrained(
        args.reference, torch_dtype=torch.bfloat16, trust_remote_code=True
    )

    dataset = load_dataset("json", data_files=train_path, split="train")

    cfg = DPOConfig(
        output_dir=args.output,
        beta=args.beta,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_length,
        max_steps=args.max_steps,
        seed=args.seed,
        data_seed=args.seed,
        # every-step logging when we need the Exp2 displacement trajectory,
        # otherwise the lighter cadence used for the Exp1 runs
        logging_steps=1 if args.log_history else 5,
        # Never let the Trainer write per-epoch checkpoints: those include fp32
        # optimizer state (~3x model size each) and filled the 100G disk. We only
        # need the final policy weights, saved once via save_model() below.
        save_strategy="no",
        bf16=True,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = DPOTrainer(
        model=policy,
        ref_model=ref,
        args=cfg,
        train_dataset=dataset,
        processing_class=tok,
    )
    trainer.train()

    if args.log_history:
        lh_path = (
            args.log_history
            if Path(args.log_history).is_absolute()
            else str(here / args.log_history)
        )
        Path(lh_path).parent.mkdir(parents=True, exist_ok=True)
        with open(lh_path, "w") as f:
            json.dump(trainer.state.log_history, f, indent=2)

    if args.max_steps <= 0 and not args.no_save:
        trainer.save_model(args.output)
        tok.save_pretrained(args.output)


if __name__ == "__main__":
    main()
