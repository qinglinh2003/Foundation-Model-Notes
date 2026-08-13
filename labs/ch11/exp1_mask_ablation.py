"""
Lab 11 -- Experiment 1: Response-only mask vs no-mask
=====================================================
Compare two checkpoints that differ only in mask_prompt=True vs False.

CAUTION on the loss table: the masked run averages loss over response tokens
only, while the no-mask run averages over prompt+response tokens. Prompt tokens
are typically lower-loss, so the no-mask number is usually *smaller* -- this does
NOT mean no-mask trains better. The decisive comparison is the eval table
(instruction-following), not the train-loss columns; always run this with
--masked-jsonl/--nomask-jsonl so the eval table is present.

Outputs:
  answers/exp1_mask_ablation_output.md
  optional answers/figures/exp1_mask_ablation.png if matplotlib is available
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

import exp2_instruction_eval as exp2


def read_loss_log(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def loss_summary(paths: dict[str, Path]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for name, path in paths.items():
        rows = read_loss_log(path)
        losses = [float(row["loss"]) for row in rows]
        summary[name] = {
            "steps": len(rows),
            "first_loss": losses[0],
            "last_loss": losses[-1],
            "mean_loss": statistics.mean(losses),
        }
    return summary


def loss_markdown(summary: dict[str, dict[str, float]]) -> str:
    lines = [
        "| run | steps | first_loss | last_loss | mean_loss |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, vals in summary.items():
        lines.append(
            f"| {name} | {int(vals['steps'])} | {vals['first_loss']:.4f} | "
            f"{vals['last_loss']:.4f} | {vals['mean_loss']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def maybe_plot(paths: dict[str, Path], out: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    for name, path in paths.items():
        rows = read_loss_log(path)
        plt.plot([row["step"] for row in rows], [row["loss"] for row in rows], label=name)
    plt.xlabel("optimizer step")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out)
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--masked-log", type=Path, required=True)
    p.add_argument("--nomask-log", type=Path, required=True)
    p.add_argument("--masked-jsonl", type=Path)
    p.add_argument("--nomask-jsonl", type=Path)
    p.add_argument("--out", type=Path, default=Path("answers/exp1_mask_ablation_output.md"))
    p.add_argument("--figure", type=Path, default=Path("answers/figures/exp1_mask_ablation.png"))
    args = p.parse_args()

    paths = {"masked": args.masked_log, "no_mask": args.nomask_log}
    report = [
        "# Exp1 Mask Ablation\n\n",
        "## Train loss (NOT directly comparable)\n\n",
        "_Masked loss is averaged over response tokens only; no-mask over "
        "prompt+response. A lower no-mask number reflects the easier denominator, "
        "not better training -- judge the ablation by the eval table below._\n\n",
        loss_markdown(loss_summary(paths)),
    ]

    if args.masked_jsonl and args.nomask_jsonl:
        generations = exp2.read_generations(args.masked_jsonl, "masked")
        generations += exp2.read_generations(args.nomask_jsonl, "no_mask")
        eval_rows = exp2.evaluate_generations(generations)
        report.append("\n## Eval -- instruction-following (decisive)\n\n")
        report.append(exp2.markdown_table(exp2.summarize_rows(eval_rows)))
        report.append("\n### Per task_type\n\n")
        report.append(exp2.markdown_table_by_task(exp2.summarize_by_task(eval_rows)))
    else:
        report.append(
            "\n_No eval JSONLs passed -- rerun with --masked-jsonl/--nomask-jsonl "
            "for the decisive instruction-following comparison._\n"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(report))
    maybe_plot(paths, args.figure)
    print("".join(report))


if __name__ == "__main__":
    main()
