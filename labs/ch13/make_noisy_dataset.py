#!/usr/bin/env python3
"""Lab 13 Exp4: inject label noise into the frozen preference set.

Two noise mechanisms, both selecting a seeded random subset of size round(ratio*N):

  flip    -- adversarial / systematic: swap chosen<->rejected on the subset.
             Effective wrong-label rate == ratio. ratio=1.0 == train_reversed.

  random  -- symmetric label noise: on the subset, (re)assign the orientation by
             an independent fair coin. ~half of the subset lands on the correct
             label by chance, so the effective wrong-label rate ~= ratio/2.
             ratio=1.0 == fully random labels (signal -> chance).

The two mechanisms are deliberately different so the noise-ratio ablation shows
flip degrading roughly twice as fast as random for the same nominal ratio.
"""
import argparse
import json
import random
from pathlib import Path


def load_pairs(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--noise-type", choices=["flip", "random"], required=True)
    ap.add_argument("--ratio", type=float, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    train_path = args.train if Path(args.train).is_absolute() else str(here / args.train)
    pairs = load_pairs(train_path)
    n = len(pairs)
    rng = random.Random(args.seed)

    k = round(args.ratio * n)
    idx = set(rng.sample(range(n), k))

    actual_flips = 0
    out_pairs = []
    for i, p in enumerate(pairs):
        c, r = p["chosen"], p["rejected"]
        if i in idx:
            if args.noise_type == "flip":
                c, r = r, c
                actual_flips += 1
            else:  # random: independent fair coin over the orientation
                if rng.random() < 0.5:
                    c, r = r, c
                    actual_flips += 1
        out = dict(p)
        out["chosen"], out["rejected"] = c, r
        out_pairs.append(out)

    out_path = args.out if Path(args.out).is_absolute() else str(here / args.out)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for p in out_pairs:
            f.write(json.dumps(p) + "\n")

    print(json.dumps({
        "noise_type": args.noise_type,
        "nominal_ratio": args.ratio,
        "n": n,
        "subset_size": k,
        "actual_flips": actual_flips,
        "effective_wrong_rate": round(actual_flips / n, 4),
        "out": out_path,
    }, indent=2))


if __name__ == "__main__":
    main()
