#!/usr/bin/env python3
"""Lab 13 Exp2: likelihood-displacement diagnostics (trajectory + fixed-set before/after)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def main():
    # Trajectory (reference-corrected rewards across training steps)
    d = json.load(open(RES / "displacement_fwd_lr5e6.json"))
    rows = d["log_history"] if isinstance(d, dict) else d
    rows = [r for r in rows if "rewards/chosen" in r]
    step = [r["step"] for r in rows]
    r_chosen = [r["rewards/chosen"] for r in rows]
    r_rejected = [r["rewards/rejected"] for r in rows]
    r_margin = [r["rewards/margins"] for r in rows]

    fix_tr = json.load(open(RES / "displacement_fixedset_train.json"))
    fix_ho = json.load(open(RES / "displacement_fixedset_heldout.json"))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Panel A: training trajectory
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].plot(step, r_chosen, "-", color="#27ae60", linewidth=2, label="reward(chosen)")
    axes[0].plot(step, r_rejected, "-", color="#c0392b", linewidth=2, label="reward(rejected)")
    axes[0].plot(step, r_margin, "-", color="#2c7fb8", linewidth=2, label="margin")
    axes[0].fill_between(step, 0, r_chosen, color="#27ae60", alpha=0.15)
    axes[0].set_title("ref-corrected reward over training\n(chosen never drops below the reference)")
    axes[0].set_xlabel("training step")
    axes[0].set_ylabel(r"reward = $\beta(\log\pi_\theta-\log\pi_{ref})$")
    axes[0].legend(fontsize=9)

    # Panel B: fixed-set before/after logp deltas
    labels = ["chosen\n(train)", "rejected\n(train)", "chosen\n(held-out)", "rejected\n(held-out)"]
    deltas = [
        fix_tr["delta_chosen_total"], fix_tr["delta_rejected_total"],
        fix_ho["delta_chosen_total"], fix_ho["delta_rejected_total"],
    ]
    colors = ["#27ae60", "#c0392b", "#27ae60", "#c0392b"]
    xb = np.arange(len(labels))
    axes[1].axhline(0, color="black", lw=0.8)
    bars = axes[1].bar(xb, deltas, color=colors, alpha=0.85)
    for b, v in zip(bars, deltas):
        off = 0.12 if v >= 0 else -0.25
        axes[1].text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f}",
                     ha="center", fontsize=9, fontweight="bold")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(labels)
    axes[1].set_title("fixed-set $\\log\\pi$ shift (DPO $-$ SFT)\nchosen rises, margin grows by suppressing rejected")
    axes[1].set_ylabel(r"$\Delta\log\pi$ (sequence total)")

    for ax in axes:
        ax.grid(alpha=0.3)

    fig.suptitle("Exp2: no likelihood displacement; margin driven by rejected suppression", fontsize=13)
    fig.tight_layout()
    out = RES / "exp2_displacement.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    print(f"final reward chosen={r_chosen[-1]:.3f} rejected={r_rejected[-1]:.3f} margin={r_margin[-1]:.3f}")
    print(f"min reward(chosen) over training = {min(r_chosen):.4f}")


if __name__ == "__main__":
    main()
