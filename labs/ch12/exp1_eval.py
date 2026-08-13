"""
Lab 12 -- Experiment 1: LoRA vs full-SFT parity gate
====================================================
Run the frozen Lab 11-style rule-based instruction-following gates on the
Lab 12 checkpoints (full-SFT baseline vs LoRA), on Lab 12's own regenerated
`eval_frozen.jsonl`. Headline = constrained format compliance (rule-checkable
subset); leak = continuation/echo instead of a direct answer.

Reuses ch11's deterministic judging kernel (format_compliance,
direct_answer_rate, has_format_rule, summarizers) so the rubric is identical to
Lab 11 -- only the model loading and eval set are Lab 12-specific.

Loading:
  - full model dir (full_sft, *_merged):   --model <dir>
  - base + LoRA adapter:                    --model <base> --adapter <adapter_dir>

Examples:
  python exp1_eval.py --model checkpoints/full_sft --label full_sft \
      --out answers/logs/gen_full_sft.jsonl
  python exp1_eval.py --model Qwen/Qwen2.5-3B --adapter checkpoints/lora_r16 \
      --label lora_r16 --out answers/logs/gen_lora_r16.jsonl
  python exp1_eval.py --eval-jsonl answers/logs/gen_full_sft.jsonl \
      --eval-jsonl answers/logs/gen_lora_r16.jsonl --report answers/exp1_parity.md
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

CH12 = Path(__file__).resolve().parent
CH11 = CH12.parent / "ch11"
sys.path.insert(0, str(CH11))

from exp2_instruction_eval import (  # noqa: E402
    EXCLUDED_TASK_TYPES,
    Generation,
    direct_answer_rate,
    evaluate_generations,
    markdown_table,
    markdown_table_by_task,
    markdown_table_constrained,
    read_generations,
    summarize_by_task,
    summarize_constrained,
    summarize_rows,
    write_generations,
)
from model import PROMPT_TEMPLATE  # noqa: E402

EVAL_JSONL = CH12 / "data" / "eval_frozen.jsonl"


def load_eval_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def generate(model_path: str, adapter: str | None, label: str,
             out_path: Path, max_new_tokens: int = 96) -> list[Generation]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok_src = adapter if adapter else model_path
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, trust_remote_code=True,
    ).to("cuda")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    records = load_eval_records(EVAL_JSONL)
    outputs: list[Generation] = []
    for rec in records:
        prompt = PROMPT_TEMPLATE.format(instruction=rec["instruction"].strip())
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = gen[0, inputs.input_ids.shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        outputs.append(Generation(label, rec["instruction"], response, rec["task_type"]))

    write_generations(outputs, out_path)
    print(f"[gen] {label}: {len(outputs)} -> {out_path}")
    return outputs


def leak_summary(generations: list[Generation]) -> dict[str, dict[str, float]]:
    """Prompt-leak: continuation/echo instead of a direct answer (rule-based)."""
    by_model: dict[str, list[Generation]] = {}
    for g in generations:
        if g.task_type in EXCLUDED_TASK_TYPES:
            continue
        by_model.setdefault(g.model, []).append(g)
    out: dict[str, dict[str, float]] = {}
    for model_name, rows in sorted(by_model.items()):
        leaks = sum(0 if direct_answer_rate(r.instruction, r.response) else 1 for r in rows)
        out[model_name] = {"n": len(rows), "leaks": leaks, "leak_rate": leaks / len(rows)}
    return out


def markdown_leak(summary: dict[str, dict[str, float]]) -> str:
    lines = ["| model | n | leaks | leak_rate |", "|---|---:|---:|---:|"]
    for model_name, v in summary.items():
        lines.append(f"| {model_name} | {int(v['n'])} | {int(v['leaks'])} | {v['leak_rate']:.3f} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="full model dir or base model id")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (layered on --model base)")
    ap.add_argument("--label", default="model")
    ap.add_argument("--out", type=Path, default=CH12 / "answers" / "logs" / "generations.jsonl")
    ap.add_argument("--eval-jsonl", action="append", type=Path, default=[],
                    help="pre-generated generation JSONL(s) to score")
    ap.add_argument("--report", type=Path, default=CH12 / "answers" / "exp1_parity.md")
    ap.add_argument("--json-out", type=Path, default=None, help="write machine-readable summary JSON")
    args = ap.parse_args()

    gens: list[Generation] = []
    if args.model:
        gens += generate(args.model, args.adapter, args.label, args.out)
    for p in args.eval_jsonl:
        gens += read_generations(p)
    if not gens:
        raise SystemExit("pass --model (to generate) or --eval-jsonl (to score)")

    rows = evaluate_generations(gens)
    constrained = summarize_constrained(rows)
    overall = summarize_rows(rows)
    by_task = summarize_by_task(rows)
    leaks = leak_summary(gens)

    parts = ["# Lab 12 Exp1 -- LoRA vs full-SFT parity\n\n"]
    parts.append("## Headline: constrained format compliance\n\n")
    parts.append(markdown_table_constrained(constrained))
    parts.append("\n## Prompt leak (continuation/echo instead of answer)\n\n")
    parts.append(markdown_leak(leaks))
    parts.append("\n## Overall (all scored tasks)\n\n")
    parts.append(markdown_table(overall))
    parts.append("\n## Per task_type\n\n")
    parts.append(markdown_table_by_task(by_task))
    report = "".join(parts)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report)
    print(report)

    if args.json_out:
        payload = {
            "constrained_format_compliance": {
                m: v["constrained_format_compliance"] for m, v in constrained.items()},
            "format_compliance": {m: v["format_compliance"] for m, v in overall.items()},
            "leak": leaks,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
