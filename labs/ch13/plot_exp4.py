#!/usr/bin/env python3
"""Lab 13 Exp4: plot the label-noise robustness curve.

x = nominal noise ratio; one curve per mechanism (flip, random).
Two panels: mean_valence and positive_rate, with the SFT and clean-DPO
reference lines. Reads the per-point eval JSONs produced by run_exp4_noise.sh.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
RATIOS = [0.0, 0.1, 0.25, 0.4, 0.5]
TYPES = ["flip", "random"]


def load_summary(path):
    return json.load(open(path))["summary"]


def series(noise_type):
    """Return (ratios, valence, positive) for one mechanism; ratio 0.0 = clean DPO."""
    rs, val, pos = [], [], []
    for r in RATIOS:
        if r == 0.0:
            s = load_summary(RES / "eval_dpo_lr5e6.json")  # clean headline
        else:
            p = RES / f"eval_noise_{noise_type}_{r}.json"
            if not p.exists():
                continue
            s = load_summary(p)
        rs.append(r)
        val.append(s["mean_valence"])
        pos.append(s["positive_rate"])
    return rs, val, pos


def main():
    sft = load_summary(RES / "eval_sft.json")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = {"flip": "#c0392b", "random": "#2980b9"}
    labels = {"flip": "flip (adversarial, eff=ratio)",
              "random": "random (symmetric, eff≈ratio/2)"}

    for ax, key, title in [
        (axes[0], "valence", "held-out mean valence"),
        (axes[1], "positive", "held-out positive rate"),
    ]:
        for t in TYPES:
            rs, val, pos = series(t)
            y = val if key == "valence" else pos
            ax.plot(rs, y, "o-", color=colors[t], label=labels[t], linewidth=2)
        base = sft["mean_valence"] if key == "valence" else sft["positive_rate"]
        ax.axhline(base, ls="--", color="gray", label=f"SFT baseline ({base:.3f})")
        ax.set_xlabel("nominal noise ratio")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Exp4: DPO sentiment steering vs preference-label noise", fontsize=13)
    fig.tight_layout()
    out = RES / "exp4_noise_curve.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")

    # also dump a compact table
    print(f"\n{'type':8s}{'ratio':>7s}{'valence':>9s}{'pos':>7s}{'neg':>7s}")
    for t in TYPES:
        for r in RATIOS:
            src = RES / ("eval_dpo_lr5e6.json" if r == 0.0
                         else f"eval_noise_{t}_{r}.json")
            if not src.exists():
                continue
            s = load_summary(src)
            print(f"{t:8s}{r:>7}{s['mean_valence']:>9.3f}"
                  f"{s['positive_rate']:>7.2f}{s['negative_rate']:>7.2f}")


if __name__ == "__main__":
    main()
