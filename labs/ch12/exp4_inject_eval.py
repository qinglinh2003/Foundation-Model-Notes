"""
Lab 12 -- Exp4: knowledge-injection recall eval
===============================================
Different instrument than Exp1-3: those scored instruction-following *format*;
this scores whether a *novel fact* was written into the model. Metric = recall:
the canonical answer (a random number / invented word) appears in the model's
answer to a held-out paraphrase of the question.

Loading mirrors exp1_eval.py:
  - full model dir:           --model <dir>
  - base + LoRA/QLoRA adapter: --model <base> --adapter <adapter_dir>
  - base control (no train):  --model Qwen/Qwen2.5-3B   (no --adapter)

Generation uses the same PROMPT_TEMPLATE the models trained with, greedy decode.
Aggregate several pre-generated jsonl files with repeated --eval-jsonl to build
the recall-vs-rank curve, then write the report + machine-readable JSON.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch

CH12 = Path(__file__).resolve().parent
CH11 = CH12.parent / "ch11"
sys.path.insert(0, str(CH11))

from model import PROMPT_TEMPLATE  # noqa: E402

EVAL_JSONL = CH12 / "data" / "synth_eval.jsonl"


def normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower())


def recalled(answer: str, response: str) -> bool:
    """Canonical answer present as a token-substring of the response."""
    a = " " + " ".join(normalize(answer).split()) + " "
    r = " " + " ".join(normalize(response).split()) + " "
    return a in r


def generate(model_path: str, adapter: str | None, label: str,
             out_path: Path, max_new_tokens: int = 48) -> list[dict]:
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

    records = [json.loads(l) for l in EVAL_JSONL.read_text().splitlines() if l.strip()]
    rows: list[dict] = []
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
        rows.append({
            "model": label, "instruction": rec["instruction"], "response": response,
            "answer": rec["answer"], "entity": rec["entity"], "attribute": rec["attribute"],
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"[gen] {label}: {len(rows)} -> {out_path}")
    return rows


def score(rows: list[dict]) -> dict:
    by_model: dict[str, list[dict]] = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r)
    out: dict[str, dict] = {}
    for model, rs in sorted(by_model.items()):
        hits = sum(1 for r in rs if recalled(r["answer"], r["response"]))
        per_attr: dict[str, list[int]] = {}
        for r in rs:
            d = per_attr.setdefault(r["attribute"], [0, 0])
            d[1] += 1
            d[0] += 1 if recalled(r["answer"], r["response"]) else 0
        out[model] = {
            "n": len(rs), "recall": round(hits / len(rs), 4),
            "by_attribute": {k: round(v[0] / v[1], 4) for k, v in sorted(per_attr.items())},
        }
    return out


def markdown(summary: dict) -> str:
    lines = ["# Lab 12 Exp4 -- knowledge-injection recall\n",
             "## Headline: held-out fact recall\n",
             "| model | n | recall | melts_at | color | discovered_by | found_on |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for model, v in summary.items():
        a = v["by_attribute"]
        lines.append(
            f"| {model} | {v['n']} | {v['recall']:.3f} | "
            f"{a.get('melts_at', 0):.3f} | {a.get('color', 0):.3f} | "
            f"{a.get('discovered_by', 0):.3f} | {a.get('found_on', 0):.3f} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--label", default="model")
    ap.add_argument("--out", type=Path, default=CH12 / "answers" / "logs" / "gen_inject.jsonl")
    ap.add_argument("--eval-jsonl", action="append", type=Path, default=[])
    ap.add_argument("--report", type=Path, default=CH12 / "answers" / "exp4_injection.md")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    rows: list[dict] = []
    if args.model:
        rows += generate(args.model, args.adapter, args.label, args.out)
    for p in args.eval_jsonl:
        rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    if not rows:
        raise SystemExit("pass --model (to generate) or --eval-jsonl (to score)")

    summary = score(rows)
    report = markdown(summary)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report)
    print(report)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
