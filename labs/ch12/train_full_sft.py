"""
Lab 12 -- retrain the full-SFT baseline on the clean instance
=============================================================
Clean-environment rule: the full-SFT baseline is NOT a reused Lab 11 checkpoint.
It is retrained here on this instance's freshly generated data so that full-SFT,
LoRA, and QLoRA are all trained like-for-like.

This wraps Lab 11's training kernel (train.py / model.py) but overrides the data
source to read the Lab 12 clean dataset (`ch12/data/train.jsonl`) instead of
Lab 11's `build_train_set()` (which requires the gated teacher distill file).
Lab 11 source is reused, not modified.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

CH12 = Path(__file__).resolve().parent
CH11 = CH12.parent / "ch11"
sys.path.insert(0, str(CH11))

import data as d          # noqa: E402
import train as t         # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=CH12 / "data" / "train.jsonl")
    ap.add_argument("--out-dir", default=str(CH12 / "checkpoints" / "full_sft"))
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=t.TrainConfig.lr)
    ap.add_argument("--batch-size", type=int, default=t.TrainConfig.batch_size)
    ap.add_argument("--grad-accum", type=int, default=t.TrainConfig.grad_accum)
    ap.add_argument("--max-len", type=int, default=t.TrainConfig.max_len)
    ap.add_argument("--seed", type=int, default=t.TrainConfig.seed)
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--no-save-model", action="store_true")
    args = ap.parse_args()

    # Override the data source to the clean Lab 12 dataset (no teacher distill dep).
    clean_path = args.data
    if not clean_path.exists():
        raise FileNotFoundError(f"{clean_path} missing -- run prep_data.py first")
    d.build_train_set = lambda: d.read_jsonl(clean_path, default_source="dolly")
    print(f"[full_sft] data source overridden -> {clean_path}")

    cfg = t.TrainConfig(
        base_model=args.base_model,
        out_dir=args.out_dir,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_len=args.max_len,
        seed=args.seed,
        train_limit=args.train_limit,
        save_model=not args.no_save_model,
    )
    path = t.train(cfg)
    print(f"[full_sft] DONE -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
