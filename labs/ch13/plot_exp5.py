#!/usr/bin/env python3
"""Lab 13 Exp5: reference-model sensitivity (sft vs sft_nomask, policy init fixed)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def summary(path):
    return json.load(open(path))["summary"]


def main():
    sft = summary(RES / "eval_sft.json")
    leg_a = summary(RES / "eval_dpo_lr5e6.json")       # reference = sft (headline)
    leg_b = summary(RES / "eval_dpo_refnomask.json")   # reference = sft_nomask

    acc_a = json.load(open(RES / "exp3_implicit_reward_heldout.json"))["pairwise_accuracy"]
    acc_b = json.load(open(RES / "exp3_implicit_reward_refnomask.json"))["pairwise_accuracy"]

    fmt_a, fmt_b = 0.892, 0.903

    cats = ["positive", "negative", "valence", "format", r"$\hat{r}$ acc"]
    a_vals = [leg_a["positive_rate"], leg_a["negative_rate"], leg_a["mean_valence"], fmt_a, acc_a]
    b_vals = [leg_b["positive_rate"], leg_b["negative_rate"], leg_b["mean_valence"], fmt_b, acc_b]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(cats))
    w = 0.38
    ax.bar(x - w / 2, a_vals, w, label="ref = sft (headline)", color="#2c7fb8")
    ax.bar(x + w / 2, b_vals, w, label="ref = sft_nomask", color="#e67e22")
    for i, (a, b) in enumerate(zip(a_vals, b_vals)):
        ax.text(i - w / 2, a + 0.01, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(i + w / 2, b + 0.01, f"{b:.2f}", ha="center", fontsize=8)
    ax.axhline(sft["mean_valence"], ls="--", color="gray", alpha=0.6,
               label=f"SFT valence ({sft['mean_valence']:.3f})")
    ax.axhline(0.85, ls=":", color="#7f8c8d", alpha=0.7, label="format gate 0.85")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("rate / valence / accuracy")
    ax.set_title("Exp5: reference choice is not behaviorally neutral\n(policy init fixed = masked SFT; only the frozen reference changes)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = RES / "exp5_reference.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    print(f"leg A (sft): {a_vals}")
    print(f"leg B (nomask): {b_vals}")


if __name__ == "__main__":
    main()
