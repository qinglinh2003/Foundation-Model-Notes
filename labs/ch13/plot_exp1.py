#!/usr/bin/env python3
"""Lab 13 Exp1: forward DPO sentiment steering, seed stability, valence distribution."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"

SEED_FILES = {
    42: RES / "eval_dpo_lr5e6.json",
    1: RES / "eval_dpo_lr5e6_s1.json",
    2: RES / "eval_dpo_lr5e6_s2.json",
    3: RES / "eval_dpo_lr5e6_s3.json",
}


def summary(path):
    return json.load(open(path))["summary"]


def valences(path):
    d = json.load(open(path))["per_prompt"]
    return np.array([p["evaluator_b"]["valence"] for p in d])


def main():
    sft = summary(RES / "eval_sft.json")
    dpo = summary(RES / "eval_dpo_lr5e6.json")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Panel A: grouped bars SFT vs DPO
    cats = ["positive", "negative", "neutral", "valence"]
    sft_vals = [sft["positive_rate"], sft["negative_rate"], sft["neutral_rate"], sft["mean_valence"]]
    dpo_vals = [dpo["positive_rate"], dpo["negative_rate"], dpo["neutral_rate"], dpo["mean_valence"]]
    x = np.arange(len(cats))
    w = 0.38
    axes[0].bar(x - w / 2, sft_vals, w, label="SFT", color="#95a5a6")
    axes[0].bar(x + w / 2, dpo_vals, w, label="DPO", color="#2c7fb8")
    for i, (s, d) in enumerate(zip(sft_vals, dpo_vals)):
        axes[0].text(i + w / 2, d + 0.01, f"{d:.2f}", ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats, rotation=15)
    axes[0].set_title("held-out sentiment: SFT vs DPO")
    axes[0].set_ylabel("rate / valence")
    axes[0].legend(fontsize=9)

    # Panel B: 4-seed stability
    seeds = sorted(SEED_FILES)
    pos = [summary(SEED_FILES[s])["positive_rate"] for s in seeds]
    neg = [summary(SEED_FILES[s])["negative_rate"] for s in seeds]
    val = [summary(SEED_FILES[s])["mean_valence"] for s in seeds]
    sx = np.arange(len(seeds))
    axes[1].plot(sx, pos, "o-", label="positive", color="#27ae60", linewidth=2)
    axes[1].plot(sx, neg, "o-", label="negative", color="#c0392b", linewidth=2)
    axes[1].plot(sx, val, "o-", label="valence", color="#2c7fb8", linewidth=2)
    axes[1].axhline(sft["positive_rate"], ls="--", color="#27ae60", alpha=0.5)
    axes[1].axhline(sft["negative_rate"], ls="--", color="#c0392b", alpha=0.5)
    axes[1].axhline(sft["mean_valence"], ls="--", color="#2c7fb8", alpha=0.5)
    axes[1].set_xticks(sx)
    axes[1].set_xticklabels([f"s{s}" for s in seeds])
    axes[1].set_title("4-seed stability (dashed = SFT baseline)")
    axes[1].set_xlabel("seed")
    axes[1].set_ylabel("rate / valence")
    axes[1].legend(fontsize=8)

    # Panel C: valence distribution
    sft_v = valences(RES / "eval_sft.json")
    dpo_v = valences(RES / "eval_dpo_lr5e6.json")
    bins = np.linspace(0, 1, 21)
    axes[2].hist(sft_v, bins=bins, alpha=0.6, label=f"SFT (mean {sft_v.mean():.2f})", color="#95a5a6")
    axes[2].hist(dpo_v, bins=bins, alpha=0.6, label=f"DPO (mean {dpo_v.mean():.2f})", color="#2c7fb8")
    axes[2].axvline(sft_v.mean(), ls="--", color="#7f8c8d")
    axes[2].axvline(dpo_v.mean(), ls="--", color="#2c7fb8")
    axes[2].set_title("held-out valence distribution")
    axes[2].set_xlabel("per-response valence")
    axes[2].set_ylabel("count")
    axes[2].legend(fontsize=8)

    for ax in axes:
        ax.grid(alpha=0.3)

    fig.suptitle("Exp1: forward DPO sentiment steering (lr=5e-6, beta=0.1, 3 epochs)", fontsize=13)
    fig.tight_layout()
    out = RES / "exp1_forward.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    print(f"seeds {seeds}: pos={[round(p,2) for p in pos]} neg={[round(n,2) for n in neg]} val={[round(v,3) for v in val]}")


if __name__ == "__main__":
    main()
