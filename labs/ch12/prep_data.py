"""
Lab 12 -- clean-environment data preparation
============================================
Regenerates the SFT instruction data and the frozen held-out eval set on a
fresh instance, reusing the Lab 11 *generators* (not the old data files).

Clean-environment rule: nothing from a previous instance is reused. Dolly is
re-downloaded from HF, template tasks are regenerated deterministically, and the
frozen eval set is regenerated from the curated lists in ch11/data.py.

The Llama-8B teacher-distillation supplement is OPTIONAL here: it needs a gated
model (`meta-llama/Llama-3.1-8B-Instruct`) and an HF token. If
`ch11/data/distill.jsonl` is absent (the clean-instance default), the supplement
is dropped and SFT trains on dolly + template only. This does not affect the
LoRA-vs-full-SFT parity thesis, because full-SFT and the PEFT variants all train
on the *same* mix. Pass --require-distill to fail loudly instead of dropping it.

Output (under labs/ch12/data/):
    train.jsonl        SFT training records (dolly + template [+ distill])
    eval_frozen.jsonl  frozen held-out eval (never in train)
    manifest.json      per-source / per-task-type counts
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

CH12 = Path(__file__).resolve().parent
CH11 = CH12.parent / "ch11"
sys.path.insert(0, str(CH11))

import data as d  # noqa: E402  (ch11 data generators)


def build_train(require_distill: bool) -> list[d.Record]:
    recs: list[d.Record] = []
    recs += d.load_dolly(d.TARGET_COUNTS["dolly"])
    recs += d.make_template(d.TARGET_COUNTS["template"])
    distill_path = CH11 / "data" / "distill.jsonl"
    if distill_path.exists():
        recs += d.load_distill(distill_path)
        print(f"[prep] included teacher distill supplement from {distill_path}")
    elif require_distill:
        raise FileNotFoundError(
            f"{distill_path} missing and --require-distill set. Generate it with "
            "ch11/distill.py (needs HF_TOKEN + gated Llama-3.1-8B), then rerun."
        )
    else:
        print("[prep] no distill.jsonl -> dropping teacher supplement (clean-run fallback)")
    return recs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=CH12 / "data")
    ap.add_argument("--require-distill", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    train = build_train(args.require_distill)
    # regenerate the frozen eval deterministically into ch12/data (no reuse)
    eval_recs = d.load_eval(path=args.out / "eval_frozen.jsonl", n=d.TARGET_COUNTS["eval"])

    d.write_jsonl(train, args.out / "train.jsonl")
    d.write_manifest(train, args.out / "manifest.json")

    print(f"[prep] train={len(train)} eval={len(eval_recs)} -> {args.out}")
    by_source: dict[str, int] = {}
    for r in train:
        by_source[r.source] = by_source.get(r.source, 0) + 1
    print(f"[prep] train by source: {by_source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
