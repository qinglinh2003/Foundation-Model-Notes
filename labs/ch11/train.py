"""
Lab 11 -- Training loop (full SFT)
==================================
Fully provided. Full fine-tunes Qwen2.5-3B-Base on the four-source dataset using
the student-implemented sft_loss / build_labels from model.py.

On A100 80GB this runs bare (no gradient checkpointing / 8-bit Adam needed).

This file intentionally keeps imports for transformers/datasets lazy so the
unit tests run on a small CPU-only environment.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Iterable

import torch
from torch.utils.data import DataLoader, Dataset

import data
from model import SFTExample, build_labels, sft_loss


@dataclass
class TrainConfig:
    base_model: str = "Qwen/Qwen2.5-3B"
    max_len: int = 1024
    lr: float = 1e-5
    batch_size: int = 8
    grad_accum: int = 4
    epochs: int = 3
    warmup_ratio: float = 0.03        # short LR warmup -- stabilizes early steps
    lr_scheduler: str = "cosine"      # cosine decay to 0 over training; "constant" to disable
    max_grad_norm: float = 1.0        # gradient clipping -- cheap blow-up insurance
    mask_prompt: bool = True          # exp1 ablation flips this to False
    out_dir: str = "checkpoints/sft"
    seed: int = 0
    train_limit: int | None = None     # small smoke runs use this
    log_every: int = 10
    save_every_epoch: bool = False
    save_model: bool = True
    torch_dtype: str = "bfloat16"


class SFTDataset(Dataset):
    def __init__(self, records: Iterable[data.Record], tokenizer, cfg: TrainConfig):
        self.records = list(records)
        self.tokenizer = tokenizer
        self.cfg = cfg

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        record = self.records[idx]
        ex = SFTExample(record.instruction, record.response)
        return build_labels(
            self.tokenizer,
            ex,
            max_len=self.cfg.max_len,
            mask_prompt=self.cfg.mask_prompt,
        )


def collate_examples(examples: list[dict]) -> dict[str, torch.Tensor]:
    keys = ("input_ids", "attention_mask", "labels")
    return {key: torch.tensor([ex[key] for ex in examples], dtype=torch.long) for key in keys}


def write_config(cfg: TrainConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=2) + "\n")


def write_log(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in records:
            f.write(json.dumps(row) + "\n")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_tokenizer(model_name: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(model_name: str, torch_dtype: str):
    from transformers import AutoModelForCausalLM

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[torch_dtype]
    return AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=None,
        trust_remote_code=True,
    )


def build_scheduler(optimizer, cfg: TrainConfig, total_steps: int):
    """LR schedule: short warmup then cosine decay to 0. 'constant' disables it."""
    if cfg.lr_scheduler == "constant":
        return None
    from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

    warmup_steps = max(1, int(total_steps * cfg.warmup_ratio))
    factory = {
        "cosine": get_cosine_schedule_with_warmup,
        "linear": get_linear_schedule_with_warmup,
    }[cfg.lr_scheduler]
    return factory(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)


def load_training_records(cfg: TrainConfig) -> list[data.Record]:
    records = data.build_train_set()
    rng = random.Random(cfg.seed)
    rng.shuffle(records)
    if cfg.train_limit is not None:
        records = records[: cfg.train_limit]
    return records


def train(cfg: TrainConfig):
    """Run full SFT and return path to the saved checkpoint.

    Outline:
      1. load tokenizer + base model (bf16)
      2. build dataset via data.build_train_set + model.build_labels(mask_prompt)
      3. AdamW loop using model.sft_loss; log loss to answers/logs/
      4. save checkpoint to cfg.out_dir (rsync back to local -- /workspace volatile)
    """
    set_seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_config(cfg, out_dir / "train_config.json")

    tokenizer = load_tokenizer(cfg.base_model)
    records = load_training_records(cfg)
    data.write_manifest(records, Path("data") / f"manifest_{out_dir.name}.json")
    dataset = SFTDataset(records, tokenizer, cfg)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate_examples,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(cfg.base_model, cfg.torch_dtype).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    # Optimizer steps fire once per grad_accum window (plus a final partial window
    # per epoch), so total steps = ceil(batches / grad_accum) * epochs.
    steps_per_epoch = math.ceil(len(loader) / cfg.grad_accum)
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    scheduler = build_scheduler(optimizer, cfg, total_steps)

    logs: list[dict] = []
    global_step = 0
    window_loss = 0.0  # accumulated mean over the current grad_accum window

    for epoch in range(cfg.epochs):
        for micro_step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = sft_loss(model, batch) / cfg.grad_accum
            loss.backward()
            window_loss += float(loss.detach().cpu())  # already /grad_accum -> sums to mean

            if micro_step % cfg.grad_accum == 0 or micro_step == len(loader):
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg.max_grad_norm
                )
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                row = {
                    "epoch": epoch,
                    "step": global_step,
                    "loss": window_loss,
                    "lr": optimizer.param_groups[0]["lr"],
                    "grad_norm": float(grad_norm),
                    "mask_prompt": cfg.mask_prompt,
                }
                logs.append(row)
                if global_step % cfg.log_every == 0:
                    print(json.dumps(row))
                window_loss = 0.0

        if cfg.save_model and cfg.save_every_epoch:
            epoch_dir = out_dir / f"epoch_{epoch + 1}"
            model.save_pretrained(epoch_dir)
            tokenizer.save_pretrained(epoch_dir)

    if cfg.save_model:
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
    write_log(logs, Path("answers") / "logs" / f"{out_dir.name}_train_log.jsonl")
    return str(out_dir)


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default=TrainConfig.base_model)
    p.add_argument("--out-dir", default=TrainConfig.out_dir)
    p.add_argument("--max-len", type=int, default=TrainConfig.max_len)
    p.add_argument("--lr", type=float, default=TrainConfig.lr)
    p.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    p.add_argument("--grad-accum", type=int, default=TrainConfig.grad_accum)
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    p.add_argument("--warmup-ratio", type=float, default=TrainConfig.warmup_ratio)
    p.add_argument("--lr-scheduler", choices=["cosine", "linear", "constant"], default=TrainConfig.lr_scheduler)
    p.add_argument("--max-grad-norm", type=float, default=TrainConfig.max_grad_norm)
    p.add_argument("--seed", type=int, default=TrainConfig.seed)
    p.add_argument("--train-limit", type=int, default=None)
    p.add_argument("--log-every", type=int, default=TrainConfig.log_every)
    p.add_argument("--no-save-model", action="store_true", help="Smoke-test the loop without writing a checkpoint.")
    p.add_argument("--torch-dtype", choices=["bfloat16", "float16", "float32"], default=TrainConfig.torch_dtype)
    p.add_argument("--no-mask", action="store_true", help="Ablation: train on prompt tokens too.")
    args = p.parse_args()
    return TrainConfig(
        base_model=args.base_model,
        max_len=args.max_len,
        lr=args.lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        epochs=args.epochs,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler=args.lr_scheduler,
        max_grad_norm=args.max_grad_norm,
        mask_prompt=not args.no_mask,
        out_dir=args.out_dir,
        seed=args.seed,
        train_limit=args.train_limit,
        log_every=args.log_every,
        save_model=not args.no_save_model,
        torch_dtype=args.torch_dtype,
    )


if __name__ == "__main__":
    train(parse_args())
