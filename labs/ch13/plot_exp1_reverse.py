#!/usr/bin/env python3
"""Lab 13 Exp1 reverse-DPO control: forward/reverse asymmetry, reverse seed stability, format gate."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"

# reverse beta=0.03 across seeds (42 is the original run)
REV_FILES = {
    42: RES / "eval_dpo_neg_b03.json",
    1: RES / "eval_dpo_neg_b03_s1.json",
    2: RES / "eval_dpo_neg_b03_s2.json",
    3: RES / "eval_dpo_neg_b03_s3.json",
}
# per-seed bootstrap significance vs SFT, from compare_neg_b03_s*.txt (s42 = original gate run)
POS_SIG = {42: True, 1: True, 2: False, 3: True}   # 3/4 significant
NEG_SIG = {42: False, 1: False, 2: False, 3: True}  # 1/4 significant

# format gate (Lab11 constrained compliance, threshold 0.85)
GATE = {"forward (b=0.1)": 0.892, "reverse (b=0.03)": 0.833}
GATE_THRESH = 0.85


def summary(path):
    return json.load(open(path))["summary"]


def main():
    sft = summary(RES / "eval_sft.json")
    fwd = summary(RES / "eval_dpo_lr5e6.json")
    rev = summary(REV_FILES[42])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Panel A: forward / reverse asymmetry vs SFT
    cats = ["positive", "negative", "valence"]
    sft_vals = [sft["positive_rate"], sft["negative_rate"], sft["mean_valence"]]
    fwd_vals = [fwd["positive_rate"], fwd["negative_rate"], fwd["mean_valence"]]
    rev_vals = [rev["positive_rate"], rev["negative_rate"], rev["mean_valence"]]
    x = np.arange(len(cats))
    w = 0.27
    axes[0].bar(x - w, sft_vals, w, label="SFT", color="#95a5a6")
    axes[0].bar(x, fwd_vals, w, label="forward (b=0.1)", color="#2c7fb8")
    axes[0].bar(x + w, rev_vals, w, label="reverse (b=0.03)", color="#c0392b")
    for i, v in enumerate(rev_vals):
        axes[0].text(i + w, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats)
    axes[0].set_title("forward vs reverse (held-out)")
    axes[0].set_ylabel("rate / valence")
    axes[0].legend(fontsize=8)

    # Panel B: reverse 4-seed stability, filled marker = significant vs SFT
    seeds = sorted(REV_FILES)
    pos = [summary(REV_FILES[s])["positive_rate"] for s in seeds]
    neg = [summary(REV_FILES[s])["negative_rate"] for s in seeds]
    val = [summary(REV_FILES[s])["mean_valence"] for s in seeds]
    sx = np.arange(len(seeds))
    axes[1].plot(sx, pos, "-", color="#27ae60", linewidth=2, label="positive (3/4 sig)")
    axes[1].plot(sx, neg, "-", color="#c0392b", linewidth=2, label="negative (1/4 sig)")
    axes[1].plot(sx, val, "o-", color="#2c7fb8", linewidth=2, label="valence")
    for i, s in enumerate(seeds):
        axes[1].plot(i, pos[i], "o", color="#27ae60",
                     markerfacecolor="#27ae60" if POS_SIG[s] else "white", markersize=9, markeredgewidth=1.5)
        axes[1].plot(i, neg[i], "o", color="#c0392b",
                     markerfacecolor="#c0392b" if NEG_SIG[s] else "white", markersize=9, markeredgewidth=1.5)
    axes[1].axhline(sft["positive_rate"], ls="--", color="#27ae60", alpha=0.5)
    axes[1].axhline(sft["negative_rate"], ls="--", color="#c0392b", alpha=0.5)
    axes[1].axhline(sft["mean_valence"], ls="--", color="#2c7fb8", alpha=0.5)
    axes[1].set_xticks(sx)
    axes[1].set_xticklabels([f"s{s}" for s in seeds])
    axes[1].set_title("reverse b=0.03 seed stability\n(filled=sig vs SFT, dashed=SFT)")
    axes[1].set_xlabel("seed")
    axes[1].set_ylabel("rate / valence")
    axes[1].legend(fontsize=8)

    # Panel C: format gate, forward passes / reverse fails
    labels = list(GATE)
    vals = [GATE[k] for k in labels]
    colors = ["#2c7fb8" if v >= GATE_THRESH else "#c0392b" for v in vals]
    bx = np.arange(len(labels))
    axes[2].bar(bx, vals, 0.5, color=colors)
    for i, v in enumerate(vals):
        verdict = "PASS" if v >= GATE_THRESH else "FAIL"
        axes[2].text(i, v + 0.005, f"{v:.3f}\n{verdict}", ha="center", fontsize=9)
    axes[2].axhline(GATE_THRESH, ls="--", color="#7f8c8d", label=f"gate {GATE_THRESH}")
    axes[2].set_xticks(bx)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylim(0.78, 0.92)
    axes[2].set_title("Lab11 format gate")
    axes[2].set_ylabel("constrained format compliance")
    axes[2].legend(fontsize=8)

    for ax in axes:
        ax.grid(alpha=0.3)

    fig.suptitle("Exp1 reverse-DPO control: direction works, but reverse is weaker and fails the format gate", fontsize=12)
    fig.tight_layout()
    out = RES / "exp1_reverse.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    print(f"reverse seeds {seeds}: pos={[round(p,2) for p in pos]} neg={[round(n,2) for n in neg]} val={[round(v,3) for v in val]}")
    print(f"reverse mean valence={np.mean(val):.3f}")


if __name__ == "__main__":
    main()
