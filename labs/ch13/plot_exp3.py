#!/usr/bin/env python3
"""Lab 13 Exp3: implicit-reward pairwise accuracy and per-pair margin distribution."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def main():
    ho = json.load(open(RES / "exp3_implicit_reward_heldout.json"))
    tr = json.load(open(RES / "exp3_implicit_reward_train.json"))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Panel A: pairwise accuracy DPO vs SFT-self, with CIs
    groups = ["held-out\n(n=100)", "train\n(n=296)"]
    dpo_acc = [ho["pairwise_accuracy"], tr["pairwise_accuracy"]]
    sft_acc = [ho["sft_baseline_accuracy"], tr["sft_baseline_accuracy"]]
    dpo_ci = [ho["pairwise_accuracy_ci95"], tr["pairwise_accuracy_ci95"]]
    sft_ci = [ho["sft_baseline_accuracy_ci95"], tr["sft_baseline_accuracy_ci95"]]

    def err(acc, ci):
        return [[a - c[0] for a, c in zip(acc, ci)], [c[1] - a for a, c in zip(acc, ci)]]

    x = np.arange(len(groups))
    w = 0.38
    axes[0].bar(x - w / 2, sft_acc, w, yerr=err(sft_acc, sft_ci), capsize=4,
                label="SFT-self ranker", color="#95a5a6")
    axes[0].bar(x + w / 2, dpo_acc, w, yerr=err(dpo_acc, dpo_ci), capsize=4,
                label="DPO implicit reward", color="#2c7fb8")
    axes[0].axhline(0.5, ls="--", color="gray", label="chance")
    for i, a in enumerate(dpo_acc):
        axes[0].text(i + w / 2, a + 0.03, f"{a:.2f}", ha="center", fontsize=9, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(groups)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("pairwise ranking accuracy")
    axes[0].set_ylabel(r"$\hat{r}(chosen) > \hat{r}(rejected)$ rate")
    axes[0].legend(fontsize=8)

    # Panel B: per-pair r-hat margin distribution (held-out)
    margins = np.array([p["rhat_margin"] for p in ho["per_pair"]])
    correct = np.array([p["correct"] for p in ho["per_pair"]])
    bins = np.linspace(margins.min(), margins.max(), 25)
    axes[1].hist(margins[correct], bins=bins, alpha=0.7, color="#27ae60",
                 label=f"correct ({correct.sum()})")
    axes[1].hist(margins[~correct], bins=bins, alpha=0.7, color="#c0392b",
                 label=f"incorrect ({(~correct).sum()})")
    axes[1].axvline(0, color="black", lw=1)
    axes[1].axvline(margins.mean(), ls="--", color="#2c7fb8",
                    label=f"mean {margins.mean():+.3f}")
    axes[1].set_title("held-out per-pair implicit-reward margin")
    axes[1].set_xlabel(r"$\hat{r}(chosen) - \hat{r}(rejected)$")
    axes[1].set_ylabel("count")
    axes[1].legend(fontsize=8)

    for ax in axes:
        ax.grid(alpha=0.3)

    fig.suptitle("Exp3: DPO implicit reward generalizes to held-out pairs (81% vs 53% chance)", fontsize=13)
    fig.tight_layout()
    out = RES / "exp3_implicit_reward.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    print(f"held-out acc={ho['pairwise_accuracy']} sft={ho['sft_baseline_accuracy']} mean margin={margins.mean():.3f}")


if __name__ == "__main__":
    main()
