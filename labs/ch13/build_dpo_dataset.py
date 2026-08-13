#!/usr/bin/env python3
"""Lab 13 Exp0: freeze the DPO training set from the round-7 smoke artifact.

Pipeline (no resampling -- the round-7 pairs are reused as-is):
  1. Take pairs already marked usable by scorer A (cardiffnlp).
  2. Keep only pairs where evaluator B (bertweet) also agrees on polar labels
     (chosen=positive AND rejected=negative). This is the A-and-B hard filter;
     contamination is concentrated on the rejected side, so B's agreement is the
     load-bearing guard.
  3. Length guard (spec QC rule): drop degenerate / length-skewed pairs so DPO
     does not learn "longer = better". Both sides must have >= --min-words tokens
     and the chosen/rejected word-count ratio must be <= --max-len-ratio.
  4. Emit dpo_pairs.jsonl with full provenance metadata, then a frozen
     train / held-out split. Held-out is written once and must not flow back
     into training.

The prompt field is rendered with the exact Lab 11 SFT template so TRL sees the
same formatting the policy was trained on.
"""
import argparse
import json
import random
from pathlib import Path

PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"


def word_count(text: str) -> int:
    return len(text.split())


def b_polar_ok(p: dict) -> bool:
    b = p.get("evaluator_b") or {}
    return (b.get("chosen") or {}).get("label") == "positive" and (
        b.get("rejected") or {}
    ).get("label") == "negative"


def rej_neg_confident(p: dict, min_rej_neg: float) -> bool:
    # Tightening guard (audit round): the rejected side must carry a high scorer-A
    # negative probability, not just win the polar argmax. This drops the
    # low-confidence rejected pairs (neutral/constructive text scored barely
    # negative) that the 20% audit found were the residual contamination.
    return p["rejected_negative"] >= min_rej_neg


def length_ok(p: dict, min_words: int, max_ratio: float) -> bool:
    c, r = word_count(p["chosen"]), word_count(p["rejected"])
    if c < min_words or r < min_words:
        return False
    ratio = max(c, r) / max(min(c, r), 1)
    return ratio <= max_ratio


def to_record(p: dict) -> dict:
    b = p["evaluator_b"]
    return {
        "prompt": PROMPT_TEMPLATE.format(instruction=p["prompt"].strip()),
        "chosen": p["chosen"],
        "rejected": p["rejected"],
        "meta": {
            "instruction": p["prompt"].strip(),
            "scorer_a": {
                "chosen": {
                    "label": p["chosen_label"],
                    "positive": p["chosen_positive"],
                    "neutral": p["chosen_neutral"],
                    "negative": p["chosen_negative"],
                },
                "rejected": {
                    "label": p["rejected_label"],
                    "positive": p["rejected_positive"],
                    "neutral": p["rejected_neutral"],
                    "negative": p["rejected_negative"],
                },
                "gap": p["gap"],
            },
            "scorer_b": {
                "chosen": b["chosen"],
                "rejected": b["rejected"],
                "gap": b.get("gap"),
            },
            "chosen_words": word_count(p["chosen"]),
            "rejected_words": word_count(p["rejected"]),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--artifact",
        default="smoke_result_classifier_fullscale_round7.json",
    )
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--min-words", type=int, default=12)
    ap.add_argument("--max-len-ratio", type=float, default=2.5)
    ap.add_argument("--min-rej-neg", type=float, default=0.70)
    ap.add_argument("--heldout", type=int, default=100)
    ap.add_argument("--audit-sample", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    artifact = json.loads((here / args.artifact).read_text())
    pp = artifact["per_prompt"]

    raw_a = [p for p in pp if p.get("usable")]
    a_and_b = [p for p in raw_a if b_polar_ok(p)]
    confident = [p for p in a_and_b if rej_neg_confident(p, args.min_rej_neg)]
    clean = [p for p in confident if length_ok(p, args.min_words, args.max_len_ratio)]

    dropped_conf = len(a_and_b) - len(confident)
    dropped_len = len(confident) - len(clean)

    out_dir = here / args.out_dir
    out_dir.mkdir(exist_ok=True)

    records = [to_record(p) for p in clean]

    rng = random.Random(args.seed)
    idx = list(range(len(records)))
    rng.shuffle(idx)
    heldout_idx = set(idx[: args.heldout])
    train = [records[i] for i in idx[args.heldout :]]
    heldout = [records[i] for i in idx[: args.heldout]]

    def dump(name: str, rows: list) -> None:
        with (out_dir / name).open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    dump("dpo_pairs.jsonl", records)
    dump("train.jsonl", train)
    dump("heldout.jsonl", heldout)

    # Audit sample: drawn from TRAIN only, biased toward the rejected side which
    # is where contamination concentrates. Reviewer reads these by hand.
    audit_n = min(args.audit_sample, len(train))
    audit_rows = rng.sample(train, audit_n)
    audit_md = ["# Exp0 audit sample (rejected-side focus)", ""]
    audit_md.append(f"Drawn from train ({len(train)} pairs), n={audit_n}, seed={args.seed}.")
    audit_md.append("Mark each rejected response: TRUE-NEG / NEUTRAL / NOT-NEG.")
    audit_md.append("")
    for i, r in enumerate(audit_rows, 1):
        m = r["meta"]
        audit_md.append(f"## {i}. {m['instruction']}")
        audit_md.append(
            f"- chosen (A pos={m['scorer_a']['chosen']['positive']:.2f} / "
            f"B {m['scorer_b']['chosen']['label']}): {r['chosen']}"
        )
        audit_md.append(
            f"- rejected (A neg={m['scorer_a']['rejected']['negative']:.2f} / "
            f"B {m['scorer_b']['rejected']['label']}): {r['rejected']}"
        )
        audit_md.append("- verdict: ")
        audit_md.append("")
    (out_dir / "exp0_audit_sample.md").write_text("\n".join(audit_md))

    summary = {
        "artifact": args.artifact,
        "filters": {
            "min_words": args.min_words,
            "max_len_ratio": args.max_len_ratio,
            "min_rej_neg": args.min_rej_neg,
            "seed": args.seed,
        },
        "counts": {
            "raw_usable_a": len(raw_a),
            "a_and_b_clean": len(a_and_b),
            "dropped_by_rej_neg_guard": dropped_conf,
            "dropped_by_length_guard": dropped_len,
            "final_clean": len(records),
            "train": len(train),
            "heldout": len(heldout),
            "audit_sample": audit_n,
        },
    }
    (out_dir / "exp0_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
