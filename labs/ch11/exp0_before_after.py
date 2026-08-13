"""
Lab 11 -- Experiment 0: Base vs SFT (before/after)
==================================================
Headline qualitative evidence. Run the SAME held-out prompts through the base
model and the SFT model; show 5-10 side-by-side generations.

Output: answers/exp0_before_after_output.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import exp2_instruction_eval as exp2


def _cell(text: str) -> str:
    return text.replace("\n", "<br>").replace("|", "\\|")


def side_by_side_markdown(
    base_rows: list[exp2.Generation],
    sft_rows: list[exp2.Generation],
    limit: int = 10,
) -> str:
    sft_by_instruction = {row.instruction: row for row in sft_rows}
    lines = [
        "| instruction | base | sft |",
        "|---|---|---|",
    ]
    shown = 0
    for base in base_rows:
        sft = sft_by_instruction.get(base.instruction)
        if sft is None:
            continue
        lines.append(f"| {_cell(base.instruction)} | {_cell(base.response)} | {_cell(sft.response)} |")
        shown += 1
        if shown >= limit:
            break
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-jsonl", type=Path, required=True)
    p.add_argument("--sft-jsonl", type=Path, required=True)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--out", type=Path, default=Path("answers/exp0_before_after_output.md"))
    args = p.parse_args()

    report = side_by_side_markdown(
        exp2.read_generations(args.base_jsonl, model_name="base"),
        exp2.read_generations(args.sft_jsonl, model_name="sft"),
        limit=args.limit,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report)
    print(report)


if __name__ == "__main__":
    main()
