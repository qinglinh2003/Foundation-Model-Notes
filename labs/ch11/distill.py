"""
Lab 11 -- Teacher distillation helper
=====================================
Offline script for generating the small Llama-8B distilled supplement.

This is PROVIDED infrastructure, not a student TODO. It deliberately keeps the
teacher prompt short/de-fluffed so the SFT data remains a simple instruction
following task rather than a verbose assistant-style imitation task.

Example on the VPS:
    export HF_TOKEN=...
    python3 distill.py --input data/distill_prompts.jsonl --output data/distill.jsonl --limit 300

The output must be rsync'd back immediately because /workspace is non-persistent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data import Record, VALID_TASK_TYPES, write_jsonl

TEACHER_MODEL = "meta-llama/Llama-3.1-8B-Instruct"


def build_teacher_prompt(instruction: str) -> str:
    """Prompt the teacher for concise SFT demonstrations."""
    return (
        "You are generating supervised fine-tuning data for a teaching lab.\n"
        "Answer the user instruction directly in 1-3 sentences.\n"
        "Do not restate the instruction; keep the answer under 2 short sentences unless JSON or a list is requested.\n"
        "Do not include greetings, apologies, or phrases like \"I'd be happy to help\".\n"
        "Do not mention that you are a model or that this is training data.\n"
        "Return only the answer.\n\n"
        f"Instruction:\n{instruction}\n\n"
        "Answer:"
    )


def build_teacher_chat_prompt(tokenizer, instruction: str) -> str:
    """Wrap the teacher instruction with the model's instruct chat template."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": build_teacher_prompt(instruction)}],
        tokenize=False,
        add_generation_prompt=True,
    )


def tokenize_teacher_chat_prompt(tokenizer, prompt: str):
    """Tokenize a rendered chat prompt without adding duplicate special tokens."""
    return tokenizer(prompt, return_tensors="pt", add_special_tokens=False)


def clean_generation(text: str) -> str:
    """Remove common chatty wrappers from teacher output."""
    cleaned = text.strip()
    prefixes = [
        "I'd be happy to help!",
        "I'd be happy to help.",
        "Sure!",
        "Sure,",
        "Here is the answer:",
        "Here is a concise answer:",
        "Answer:",
    ]
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):].strip()
                changed = True
    return cleaned


def load_prompt_records(path: Path) -> list[Record]:
    """Load teacher prompt inputs.

    Prompt files only need `instruction` and `task_type`; responses are generated
    by the teacher. Keeping this format separate from final SFT records avoids
    dummy responses in `distill_prompts.jsonl`.
    """
    records: list[Record] = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        raw = json.loads(line)
        instruction = raw.get("instruction")
        task_type = raw.get("task_type")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f"missing instruction on line {line_no}")
        if task_type not in VALID_TASK_TYPES:
            raise ValueError(f"invalid task_type {task_type!r} on line {line_no}")
        records.append(Record(instruction.strip(), "", "distill", task_type))
    return records


def make_distilled_record(prompt_record: Record, response: str) -> Record:
    return Record(
        instruction=prompt_record.instruction,
        response=clean_generation(response),
        source="distill",
        task_type=prompt_record.task_type,
    )


def generate_responses(instructions: list[Record], model_name: str, max_new_tokens: int) -> list[Record]:
    """Run the teacher model and return distilled records.

    Heavy dependencies are imported here so the module remains testable in a
    minimal local environment.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    distilled: list[Record] = []
    for record in instructions:
        prompt = build_teacher_chat_prompt(tokenizer, record.instruction)
        inputs = tokenize_teacher_chat_prompt(tokenizer, prompt).to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True)
        distilled.append(make_distilled_record(record, response))
    return distilled


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/distill_prompts.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/distill.jsonl"))
    parser.add_argument("--model", default=TEACHER_MODEL)
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()

    prompts = load_prompt_records(args.input)[: args.limit]
    distilled = generate_responses(prompts, args.model, args.max_new_tokens)
    write_jsonl(distilled, args.output)
    print(f"wrote {len(distilled)} distilled records to {args.output}")
    print("rsync this file back to local storage immediately; /workspace is volatile.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
