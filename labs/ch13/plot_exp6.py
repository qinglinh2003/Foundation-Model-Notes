#!/usr/bin/env python3
"""Lab 13 Exp6: plot beta / over-optimization response curves."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE / "results"

POINTS = [
    {
        "beta": 0.05,
        "eval": RES / "eval_dpo_b0.05.json",
        "traj": RES / "exp6_traj_b0.05.json",
        "format": 0.898,
    },
    {
        "beta": 0.10,
        "eval": RES / "eval_dpo_lr5e6.json",
        "traj": RES / "displacement_fwd_lr5e6.json",
        "format": 0.892,
    },
    {
        "beta": 0.50,
        "eval": RES / "eval_dpo_b0.50.json",
        "traj": RES / "exp6_traj_b0.50.json",
        "format": 0.887,
    },
]


def load_summary(path):
    return json.load(open(path))["summary"]


def load_traj(path):
    data = json.load(open(path))
    rows = data.get("log_history", data) if isinstance(data, dict) else data
    return [r for r in rows if isinstance(r, dict) and "rewards/margins" in r]


def main():
    betas, valence, positive, negative, fmt, raw_margin = [], [], [], [], [], []
    for p in POINTS:
        s = load_summary(p["eval"])
        rows = load_traj(p["traj"])
        final_reward_margin = float(rows[-1]["rewards/margins"])
        betas.append(p["beta"])
        valence.append(s["mean_valence"])
        positive.append(s["positive_rate"])
        negative.append(s["negative_rate"])
        fmt.append(p["format"])
        raw_margin.append(final_reward_margin / p["beta"])

    sft = load_summary(RES / "eval_sft.json")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].plot(betas, valence, "o-", label="mean valence", linewidth=2)
    axes[0].plot(betas, positive, "o-", label="positive rate", linewidth=2)
    axes[0].plot(betas, negative, "o-", label="negative rate", linewidth=2)
    axes[0].axhline(sft["mean_valence"], ls="--", color="gray",
                    label=f"SFT valence ({sft['mean_valence']:.3f})")
    axes[0].set_title("held-out sentiment")
    axes[0].set_ylabel("rate / valence")
    axes[0].legend(fontsize=8)

    axes[1].plot(betas, fmt, "o-", color="#2c7fb8", linewidth=2)
    axes[1].axhline(0.85, ls="--", color="gray", label="format gate 0.85")
    axes[1].set_title("Lab11 constrained format")
    axes[1].set_ylabel("format compliance")
    axes[1].legend(fontsize=8)

    axes[2].plot(betas, raw_margin, "o-", color="#8e44ad", linewidth=2)
    axes[2].set_title("final raw log-ratio margin")
    axes[2].set_ylabel("reward margin / beta")

    for ax in axes:
        ax.set_xlabel("DPO beta")
        ax.set_xscale("log")
        ax.set_xticks(betas)
        ax.set_xticklabels([str(b) for b in betas])
        ax.grid(alpha=0.3)

    fig.suptitle("Exp6: beta response under fixed lr=5e-6, 3 epochs, seed=42", fontsize=13)
    fig.tight_layout()
    out = RES / "exp6_beta_curve.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")

    print(f"\n{'beta':>5s}{'valence':>9s}{'pos':>7s}{'neg':>7s}{'format':>9s}{'raw_margin':>12s}")
    for beta, val, pos, neg, form, margin in zip(betas, valence, positive, negative, fmt, raw_margin):
        print(f"{beta:>5.2f}{val:>9.3f}{pos:>7.2f}{neg:>7.2f}{form:>9.3f}{margin:>12.3f}")


if __name__ == "__main__":
    main()
