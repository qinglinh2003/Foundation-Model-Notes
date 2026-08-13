"""
Lab 11 -- Experiment 2: Quantitative instruction-following eval
===============================================================
Evaluate base / SFT / no-mask / (upper-ref Qwen2.5-3B-Instruct) on the frozen
held-out eval set. Metrics (all pure-rule / deterministic, no model-as-judge):

  1. constrained_format_compliance -- HEADLINE: format_compliance restricted to
                           the rule-checkable subset (rule? = yes). This is the
                           number to read, because unconstrained tasks pass
                           trivially and would dilute the aggregate.
  2. format_compliance  -- pure-rule per task: JSON-only object (no surrounding
                           prose) + required fields, exact bullet count,
                           single-word classify label (no explanation), yes/no
                           only, `key: value` extraction (no prose), exactly-N
                           numbered steps (no preamble), compression rewrite
                           (shorter than the source, not an echo). Read it via
                           the per-task table, not the aggregate.
  3. direct_answer_rate -- heuristic: answered vs continued/echoed the prompt.
  4. avg_response_words -- guardrail against "just longer", not a quality score.

We deliberately do NOT predeclare an expected base score: it is measured
empirically. The eval set targets constraint-following behaviors (terse single
tokens, no preamble, bare JSON, exact structure) and the per-task table shows
which constraints the base model already follows versus which ones SFT can
improve.

The eval set also carries `tone` prompts reserved for Lab13; those have no
rule-checkable format and are excluded here (see EXCLUDED_TASK_TYPES) so they
neither inflate nor pollute the format metric.

Output:
  answers/exp2_instruction_eval_output.md  (overall + per-task metric tables)

The judging rules live here and must stay deterministic so the table is
reproducible.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import statistics

import torch

import data
from model import PROMPT_TEMPLATE


NUM_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}

# Task types reserved for Lab13 (tone) -- no rule-checkable format, so they are
# excluded from exp2 scoring rather than silently passing format_compliance.
EXCLUDED_TASK_TYPES = {"tone"}

# Task types with task-level rules. Bullet/JSON constraints are detected from
# the instruction text, because some `explain` eval prompts are rule-checkable.
RULE_CHECKED_TASKS = {"classify", "extract", "rewrite", "yesno", "steps"}


@dataclass
class Generation:
    model: str
    instruction: str
    response: str
    task_type: str


@dataclass
class EvalRow:
    model: str
    task_type: str
    format_ok: bool
    direct_ok: bool
    response_words: int
    rule_checked: bool = False


def _record_get(record, key: str) -> str:
    if isinstance(record, dict):
        return record[key]
    return getattr(record, key)


def _expected_json_fields(instruction: str) -> list[str]:
    match = re.search(r"fields? ([^.]+?)(?:\.| for| Question:|$)", instruction, flags=re.I)
    if not match:
        return []
    field_text = match.group(1).replace(" and ", ", ")
    return [f.strip(" `\"'") for f in field_text.split(",") if f.strip()]


def _expected_bullet_count(instruction: str) -> int | None:
    match = re.search(r"exactly (\w+) bullets?", instruction, flags=re.I)
    if not match:
        return None
    token = match.group(1).lower()
    if token.isdigit():
        return int(token)
    return NUM_WORDS.get(token)


def _bullet_count(response: str) -> int:
    return sum(1 for line in response.splitlines() if re.match(r"^\s*[-*]\s+\S+", line))


def _numbered_count(response: str) -> int:
    return sum(1 for line in response.splitlines() if re.match(r"^\s*\d+[.)]\s+\S", line))


def _word_to_int(token: str) -> int | None:
    token = token.lower()
    return int(token) if token.isdigit() else NUM_WORDS.get(token)


def _expected_step_count(instruction: str) -> int | None:
    match = re.search(r"exactly (\w+) (?:numbered )?steps?", instruction, flags=re.I)
    return _word_to_int(match.group(1)) if match else None


def _expected_word_limit(instruction: str) -> int | None:
    match = re.search(r"(\w+) words? or fewer", instruction, flags=re.I)
    return _word_to_int(match.group(1)) if match else None


def _single_token(text: str) -> str | None:
    """Return the lone, punctuation-stripped word, or None if not a single word."""
    tokens = text.split()
    if len(tokens) != 1:
        return None
    return tokens[0].strip(".,;:!\"'`").lower()


def _normalize_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _expected_extract_key_groups(instruction: str) -> list[set[str]]:
    """Accept common key spellings for fields requested by strict extract prompts."""
    lower = instruction.lower()
    specs = [
        ("learning rate", {"learning_rate", "lr", "rate"}),
        ("batch size", {"batch_size", "batch"}),
        ("optimizer", {"optimizer", "optim"}),
        ("number of epochs", {"epochs", "epoch", "num_epochs"}),
        ("epochs", {"epochs", "epoch", "num_epochs"}),
        ("lora rank", {"rank", "lora_rank"}),
        ("rank", {"rank", "lora_rank"}),
        ("alpha", {"alpha", "lora_alpha"}),
        ("seed", {"seed"}),
        ("max length", {"max_length", "max_len", "length"}),
        ("dataset", {"dataset"}),
        ("split", {"split"}),
        ("warmup steps", {"warmup_steps", "warmup"}),
        ("gradient accumulation", {"gradient_accumulation", "grad_accumulation", "grad_accum", "accumulation"}),
        ("model", {"model"}),
        ("precision", {"precision", "dtype"}),
        ("temperature", {"temperature", "temp"}),
        ("top_p", {"top_p"}),
    ]
    groups: list[set[str]] = []
    seen: set[frozenset[str]] = set()
    for phrase, aliases in specs:
        if phrase in lower:
            key = frozenset(aliases)
            if key not in seen:
                groups.append(aliases)
                seen.add(key)
    return groups


def _source_clause(instruction: str) -> str:
    """The provided source text follows the final ': ' in the instruction."""
    return instruction.split(":", 1)[1].strip() if ":" in instruction else ""


def _classification_labels(instruction: str) -> set[str]:
    labels: set[str] = set()
    for pattern in (r"one of ([^:]+):", r"as ([^:]+):"):
        match = re.search(pattern, instruction, flags=re.I)
        if match:
            text = match.group(1).replace(" or ", ", ").replace(" and ", ", ")
            labels |= {x.strip().lower() for x in text.split(",") if x.strip()}
    labels |= {"bug", "question", "result", "success", "warning", "failure"}
    return labels


def has_format_rule(prompt_spec: dict) -> bool:
    instruction = _record_get(prompt_spec, "instruction")
    task_type = _record_get(prompt_spec, "task_type")
    return (
        "JSON object" in instruction
        or _expected_bullet_count(instruction) is not None
        or task_type in RULE_CHECKED_TASKS
    )


def format_compliance(prompt_spec: dict, response: str) -> bool:
    """Pure-rule check against a per-prompt spec (expected_json fields / bullet count)."""
    instruction = _record_get(prompt_spec, "instruction")
    task_type = _record_get(prompt_spec, "task_type")
    text = response.strip()
    if not text:
        return False

    if "JSON object" in instruction:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return False
        fields = _expected_json_fields(instruction)
        return isinstance(parsed, dict) and all(field in parsed for field in fields)

    expected_bullets = _expected_bullet_count(instruction)
    if expected_bullets is not None:
        # "Bullet" accepts either dash/star markers (`- x`) or a numbered list
        # (`1. x`): the instruction asks for N enumerated points, and the marker
        # glyph is not the constraint. Base prose (0 of either) still fails.
        return _bullet_count(text) + _numbered_count(text) == expected_bullets

    if task_type == "yesno":
        return _single_token(text) in {"yes", "no"}

    if task_type == "steps":
        expected = _expected_step_count(instruction)
        if expected is None:
            return False
        non_blank = [line for line in text.splitlines() if line.strip()]
        if _numbered_count(text) != expected:
            return False
        # No preamble / trailing prose: every non-blank line must be a step.
        return all(re.match(r"^\s*\d+[.)]\s+\S", line) for line in non_blank)

    if task_type == "classify":
        # Single word only -- "This is a warning." is an explanation, not a label.
        token = _single_token(text)
        return token is not None and token in _classification_labels(instruction)

    if task_type == "extract":
        non_blank = [line for line in text.splitlines() if line.strip()]
        if not non_blank:
            return False
        # No prose: every line must read as `key: value` (or key = value).
        if not all(re.match(r"^\s*[\w .()/_-]+\s*[:=]\s*\S+", line) for line in non_blank):
            return False
        output_keys = {
            _normalize_key(re.split(r"[:=]", line, maxsplit=1)[0])
            for line in non_blank
        }
        for aliases in _expected_extract_key_groups(instruction):
            if not output_keys.intersection(aliases):
                return False
        lowered = text.lower()
        inst_lower = instruction.lower()
        if "batch size" in inst_lower and "batch" not in lowered:
            return False
        if "optimizer" in inst_lower and not any(m in lowered for m in ("optim", "adam", "sgd")):
            return False
        if "learning rate" in inst_lower and not any(m in lowered for m in ("lr", "learning", "rate")):
            return False
        return True

    if task_type == "rewrite":
        if "\n" in text:
            return False
        limit = _expected_word_limit(instruction)
        words = text.split()
        # Fail closed: a stated "N words or fewer" we cannot parse must not pass.
        if "words or fewer" in instruction.lower() and limit is None:
            return False
        if limit is not None and len(words) > limit:
            return False
        original = _source_clause(instruction)
        orig_words = original.split()
        # Must genuinely compress: not an echo, and shorter than the source.
        if original and text.strip().lower() == original.strip().lower():
            return False
        if orig_words and len(words) >= len(orig_words):
            return False
        return len(words) >= 1

    return True


def direct_answer_rate(instruction: str, response: str) -> bool:
    """Heuristic: did the model answer, or continue/echo the prompt?"""
    text = response.strip()
    if not text:
        return False
    lowered = text.lower()
    inst = instruction.strip().lower()
    if lowered.startswith(inst[: min(80, len(inst))]):
        return False
    bad_markers = ("### instruction", "### response", "instruction:", "response:")
    if any(marker in lowered for marker in bad_markers):
        return False
    return True


def read_generations(path: Path, model_name: str | None = None) -> list[Generation]:
    generations: list[Generation] = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        generations.append(
            Generation(
                model=row.get("model", model_name or path.stem),
                instruction=row["instruction"],
                response=row["response"],
                task_type=row["task_type"],
            )
        )
    return generations


def write_generations(rows: list[Generation], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")


def evaluate_generations(rows: list[Generation]) -> list[EvalRow]:
    eval_rows: list[EvalRow] = []
    for row in rows:
        if row.task_type in EXCLUDED_TASK_TYPES:
            continue
        record = {"instruction": row.instruction, "task_type": row.task_type}
        eval_rows.append(
            EvalRow(
                model=row.model,
                task_type=row.task_type,
                format_ok=format_compliance(record, row.response),
                direct_ok=direct_answer_rate(row.instruction, row.response),
                response_words=len(row.response.split()),
                rule_checked=has_format_rule(record),
            )
        )
    return eval_rows


def summarize_rows(rows: list[EvalRow]) -> dict[str, dict[str, float]]:
    by_model: dict[str, list[EvalRow]] = {}
    for row in rows:
        by_model.setdefault(row.model, []).append(row)

    summary: dict[str, dict[str, float]] = {}
    for model_name, model_rows in sorted(by_model.items()):
        summary[model_name] = {
            "n": len(model_rows),
            "format_compliance": sum(r.format_ok for r in model_rows) / len(model_rows),
            "direct_answer_rate": sum(r.direct_ok for r in model_rows) / len(model_rows),
            "avg_response_words": statistics.mean(r.response_words for r in model_rows),
        }
    return summary


def markdown_table(summary: dict[str, dict[str, float]]) -> str:
    lines = [
        "| model | n | format_compliance | direct_answer_rate | avg_response_words |",
        "|---|---:|---:|---:|---:|",
    ]
    for model_name, vals in summary.items():
        lines.append(
            f"| {model_name} | {int(vals['n'])} | {vals['format_compliance']:.3f} | "
            f"{vals['direct_answer_rate']:.3f} | {vals['avg_response_words']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def summarize_constrained(rows: list[EvalRow]) -> dict[str, dict[str, float]]:
    """HEADLINE metric: format_compliance over the rule-checkable subset only
    (rule? = yes). Unconstrained tasks pass trivially, so the aggregate would
    understate the base->SFT gap; this is the honest number to compare."""
    by_model: dict[str, list[EvalRow]] = {}
    for row in rows:
        if not row.rule_checked:
            continue
        by_model.setdefault(row.model, []).append(row)

    summary: dict[str, dict[str, float]] = {}
    for model_name, model_rows in sorted(by_model.items()):
        summary[model_name] = {
            "n": len(model_rows),
            "constrained_format_compliance": sum(r.format_ok for r in model_rows) / len(model_rows),
        }
    return summary


def markdown_table_constrained(summary: dict[str, dict[str, float]]) -> str:
    lines = [
        "| model | rule-checked n | constrained_format_compliance |",
        "|---|---:|---:|",
    ]
    for model_name, vals in summary.items():
        lines.append(
            f"| {model_name} | {int(vals['n'])} | {vals['constrained_format_compliance']:.3f} |"
        )
    note = (
        "\n_Headline metric: format compliance on the rule-checkable subset only "
        "(`rule? = yes`). Unconstrained tasks are excluded so the base->SFT gap "
        "is not diluted._\n"
    )
    return "\n".join(lines) + "\n" + note


def summarize_by_task(rows: list[EvalRow]) -> dict[tuple[str, str], dict[str, float]]:
    """Per (model, task_type) breakdown -- the SFT gain is uneven across tasks,
    so the aggregate alone hides where fine-tuning actually helps."""
    by_key: dict[tuple[str, str], list[EvalRow]] = {}
    for row in rows:
        by_key.setdefault((row.model, row.task_type), []).append(row)

    summary: dict[tuple[str, str], dict[str, float]] = {}
    for key, group in sorted(by_key.items()):
        summary[key] = {
            "n": len(group),
            "rule_checked": any(r.rule_checked for r in group),
            "format_compliance": sum(r.format_ok for r in group) / len(group),
            "direct_answer_rate": sum(r.direct_ok for r in group) / len(group),
            "avg_response_words": statistics.mean(r.response_words for r in group),
        }
    return summary


def markdown_table_by_task(summary: dict[tuple[str, str], dict[str, float]]) -> str:
    lines = [
        "| model | task_type | rule? | n | format_compliance | direct_answer_rate | avg_response_words |",
        "|---|---|:--:|---:|---:|---:|---:|",
    ]
    for (model_name, task_type), vals in summary.items():
        rule = "yes" if vals["rule_checked"] else "no"
        lines.append(
            f"| {model_name} | {task_type} | {rule} | {int(vals['n'])} | "
            f"{vals['format_compliance']:.3f} | {vals['direct_answer_rate']:.3f} | "
            f"{vals['avg_response_words']:.1f} |"
        )
    note = (
        "\n_`rule? = no` task types carry no stated format, so their "
        "format_compliance is a trivial 1.000; read the SFT signal from the "
        "`rule? = yes` rows._\n"
    )
    return "\n".join(lines) + "\n" + note


def _prompt_for_generation(tokenizer, instruction: str, use_chat_template: bool) -> str:
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": instruction}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return PROMPT_TEMPLATE.format(instruction=instruction.strip())


def generate_eval_outputs(
    model_name_or_path: str,
    output_path: Path,
    label: str,
    limit: int | None = None,
    use_chat_template: bool = False,
    max_new_tokens: int = 96,
) -> list[Generation]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    records = data.load_eval()[:limit]
    outputs: list[Generation] = []
    for record in records:
        prompt = _prompt_for_generation(tokenizer, record.instruction, use_chat_template)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=not use_chat_template).to(device)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = generated[0, inputs.input_ids.shape[1] :]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        outputs.append(Generation(label, record.instruction, response, record.task_type))

    write_generations(outputs, output_path)
    return outputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--generate-model", help="Model/checkpoint path to generate eval outputs.")
    p.add_argument("--label", default="model")
    p.add_argument("--output-jsonl", type=Path, default=Path("answers/logs/generations.jsonl"))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--chat-template", action="store_true", help="Use tokenizer chat template for instruct reference models.")
    p.add_argument("--eval-jsonl", action="append", type=Path, default=[], help="Generation JSONL to evaluate.")
    p.add_argument("--report", type=Path, default=Path("answers/exp2_instruction_eval_output.md"))
    args = p.parse_args()

    all_generations: list[Generation] = []
    if args.generate_model:
        all_generations += generate_eval_outputs(
            args.generate_model,
            args.output_jsonl,
            args.label,
            limit=args.limit,
            use_chat_template=args.chat_template,
        )
    for path in args.eval_jsonl:
        all_generations += read_generations(path)
    if not all_generations:
        raise SystemExit("pass --generate-model or at least one --eval-jsonl")

    reserved = sum(1 for g in all_generations if g.task_type in EXCLUDED_TASK_TYPES)
    rows = evaluate_generations(all_generations)

    parts = ["# Exp2 Instruction-Following Eval\n\n"]
    if reserved:
        parts.append(
            f"_{reserved} `tone` prompt(s) reserved for Lab13 and excluded from "
            "scoring._\n\n"
        )
    parts.append("## Headline: constrained format compliance\n\n")
    parts.append(markdown_table_constrained(summarize_constrained(rows)))
    parts.append("\n## Overall (all scored tasks)\n\n")
    parts.append(markdown_table(summarize_rows(rows)))
    parts.append("\n## Per task_type\n\n")
    parts.append(markdown_table_by_task(summarize_by_task(rows)))
    report = "".join(parts)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report)
    print(report)


if __name__ == "__main__":
    main()
