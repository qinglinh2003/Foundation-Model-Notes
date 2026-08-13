"""
Generate the Lab 11 report artifacts.

Outputs:
  answers/report.md
  answers/report.html
  answers/report.pdf
  answers/figures/lab11_*.png

The report is generated from the frozen v3 generation JSONL files and the
current deterministic scorer, so metric tables stay aligned with the code.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from weasyprint import HTML

import exp2_instruction_eval as evals


ROOT = Path(__file__).resolve().parent
ANSWERS = ROOT / "answers"
FIGURES = ANSWERS / "figures"

GEN_FILES = {
    "base": ANSWERS / "logs" / "base_eval_v3.jsonl",
    "masked SFT": ANSWERS / "logs" / "sft_eval_v3.jsonl",
    "no-mask SFT": ANSWERS / "logs" / "nomask_eval_v3.jsonl",
}

MODEL_ORDER = ["base", "masked SFT", "no-mask SFT"]
TASK_ORDER = ["extract", "explain", "rewrite", "format", "steps", "classify", "yesno"]
COLORS = {
    "base": "#6f7d8c",
    "masked SFT": "#2574a9",
    "no-mask SFT": "#d17a22",
}


@dataclass
class CaseStudy:
    title: str
    instruction: str
    base: str
    sft: str
    nomask: str | None = None
    point: str = ""


def load_generations() -> dict[str, list[evals.Generation]]:
    generations: dict[str, list[evals.Generation]] = {}
    for label, path in GEN_FILES.items():
        rows = evals.read_generations(path, model_name=label)
        # Historical JSONLs contain model labels "sft" / "no-mask"; normalize
        # in memory so report labels read cleanly.
        normalized = [
            evals.Generation(label, row.instruction, row.response, row.task_type)
            for row in rows
        ]
        generations[label] = normalized
    return generations


def evaluate(generations: dict[str, list[evals.Generation]]) -> list[evals.EvalRow]:
    rows: list[evals.EvalRow] = []
    for model in MODEL_ORDER:
        rows.extend(evals.evaluate_generations(generations[model]))
    return rows


def constrained_summary(rows: list[evals.EvalRow]) -> dict[str, float]:
    by_model: dict[str, list[evals.EvalRow]] = defaultdict(list)
    for row in rows:
        if row.rule_checked:
            by_model[row.model].append(row)
    return {
        model: sum(r.format_ok for r in by_model[model]) / len(by_model[model])
        for model in MODEL_ORDER
    }


def overall_summary(rows: list[evals.EvalRow]) -> dict[str, dict[str, float]]:
    by_model: dict[str, list[evals.EvalRow]] = defaultdict(list)
    for row in rows:
        by_model[row.model].append(row)
    return {
        model: {
            "n": len(by_model[model]),
            "format": sum(r.format_ok for r in by_model[model]) / len(by_model[model]),
            "direct": sum(r.direct_ok for r in by_model[model]) / len(by_model[model]),
            "words": sum(r.response_words for r in by_model[model]) / len(by_model[model]),
        }
        for model in MODEL_ORDER
    }


def per_task_summary(rows: list[evals.EvalRow]) -> dict[str, dict[str, float]]:
    by_key: dict[tuple[str, str], list[evals.EvalRow]] = defaultdict(list)
    for row in rows:
        by_key[(row.model, row.task_type)].append(row)
    table: dict[str, dict[str, float]] = {}
    for task in TASK_ORDER:
        table[task] = {}
        for model in MODEL_ORDER:
            group = by_key[(model, task)]
            table[task][model] = sum(r.format_ok for r in group) / len(group)
    return table


def prompt_leak_counts(generations: dict[str, list[evals.Generation]]) -> dict[str, int]:
    markers = ("### instruction", "### response", "instruction:", "response:")
    counts = {}
    for model, rows in generations.items():
        counts[model] = sum(any(m in row.response.lower() for m in markers) for row in rows)
    return counts


def full_avg_words(generations: dict[str, list[evals.Generation]]) -> dict[str, float]:
    return {
        model: sum(len(row.response.split()) for row in rows) / len(rows)
        for model, rows in generations.items()
    }


def explain_breakdown(generations: dict[str, list[evals.Generation]], model: str) -> Counter:
    counts: Counter = Counter()
    for row in generations[model]:
        if row.task_type != "explain":
            continue
        expected = evals._expected_bullet_count(row.instruction)
        dash = evals._bullet_count(row.response)
        numbered = evals._numbered_count(row.response)
        total = dash + numbered
        if total == expected and dash:
            counts["dash bullets"] += 1
        elif total == expected and numbered:
            counts["numbered list"] += 1
        elif total == 0:
            counts["prose"] += 1
        else:
            counts["wrong count"] += 1
    return counts


def read_train_log(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip().startswith("{"):
            rows.append(json.loads(line))
    return rows


def find_case(generations: dict[str, list[evals.Generation]], needle: str) -> CaseStudy:
    paired: dict[str, dict[str, evals.Generation]] = defaultdict(dict)
    for model, rows in generations.items():
        for row in rows:
            paired[row.instruction][model] = row
    for instruction, group in paired.items():
        if needle in instruction:
            return CaseStudy(
                title="",
                instruction=instruction,
                base=group["base"].response,
                sft=group["masked SFT"].response,
                nomask=group["no-mask SFT"].response,
            )
    raise KeyError(needle)


def wrap_code(text: str, width: int = 86, max_chars: int = 700) -> str:
    text = text.strip()
    if len(text) > max_chars:
        text = text[: max_chars - 3].rstrip() + "..."
    lines = []
    for line in text.splitlines():
        if len(line) <= width:
            lines.append(line)
        else:
            lines.extend(textwrap.wrap(line, width=width, break_long_words=False))
    return "\n".join(lines)


def save_bar_chart(path: Path, labels: list[str], series: dict[str, list[float]], title: str, ylabel: str) -> None:
    x = np.arange(len(labels))
    width = 0.24
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for i, model in enumerate(MODEL_ORDER):
        values = series[model]
        offset = (i - 1) * width
        bars = ax.bar(x + offset, values, width, label=model, color=COLORS[model])
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_title(title, fontsize=14, weight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylim(0, max(1.08, max(max(v) for v in series.values()) * 1.18))
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.10))
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_figures(
    rows: list[evals.EvalRow],
    generations: dict[str, list[evals.Generation]],
    constrained: dict[str, float],
    overall: dict[str, dict[str, float]],
    per_task: dict[str, dict[str, float]],
) -> dict[str, Path]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figs: dict[str, Path] = {}

    figs["headline"] = FIGURES / "lab11_headline_metrics.png"
    save_bar_chart(
        figs["headline"],
        ["Constrained", "Overall", "Direct answer"],
        {
            model: [constrained[model], overall[model]["format"], overall[model]["direct"]]
            for model in MODEL_ORDER
        },
        "Instruction-following metrics",
        "score",
    )

    figs["per_task"] = FIGURES / "lab11_per_task_compliance.png"
    save_bar_chart(
        figs["per_task"],
        TASK_ORDER,
        {model: [per_task[task][model] for task in TASK_ORDER] for model in MODEL_ORDER},
        "Format compliance by task type",
        "format compliance",
    )

    figs["delta"] = FIGURES / "lab11_task_delta.png"
    x = np.arange(len(TASK_ORDER))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    masked_delta = [per_task[t]["masked SFT"] - per_task[t]["base"] for t in TASK_ORDER]
    nomask_delta = [per_task[t]["no-mask SFT"] - per_task[t]["base"] for t in TASK_ORDER]
    ax.bar(x - 0.18, masked_delta, 0.36, label="masked SFT - base", color=COLORS["masked SFT"])
    ax.bar(x + 0.18, nomask_delta, 0.36, label="no-mask SFT - base", color=COLORS["no-mask SFT"])
    ax.axhline(0, color="#222", linewidth=0.8)
    ax.set_title("Per-task gain over base", fontsize=14, weight="bold")
    ax.set_ylabel("delta in format compliance")
    ax.set_xticks(x)
    ax.set_xticklabels(TASK_ORDER)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.10))
    fig.tight_layout()
    fig.savefig(figs["delta"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    figs["words"] = FIGURES / "lab11_response_words.png"
    all_words = full_avg_words(generations)
    save_bar_chart(
        figs["words"],
        ["All 200 generations", "Scored 194 tasks"],
        {model: [all_words[model], overall[model]["words"]] for model in MODEL_ORDER},
        "Response length drops after SFT",
        "average words",
    )

    figs["leak"] = FIGURES / "lab11_prompt_leak.png"
    leaks = prompt_leak_counts(generations)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    bars = ax.bar(MODEL_ORDER, [leaks[m] for m in MODEL_ORDER], color=[COLORS[m] for m in MODEL_ORDER])
    for bar, val in zip(bars, [leaks[m] for m in MODEL_ORDER]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.35, str(val), ha="center", va="bottom", fontsize=10)
    ax.set_title("Prompt continuation / leak markers", fontsize=14, weight="bold")
    ax.set_ylabel("count out of 200")
    ax.set_ylim(0, max(leaks.values()) + 5)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(figs["leak"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    figs["explain"] = FIGURES / "lab11_explain_breakdown.png"
    categories = ["dash bullets", "numbered list", "prose", "wrong count"]
    sft_counts = explain_breakdown(generations, "masked SFT")
    nomask_counts = explain_breakdown(generations, "no-mask SFT")
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    bottom = np.zeros(2)
    palette = ["#2b8cbe", "#7bccc4", "#d95f0e", "#756bb1"]
    for cat, color in zip(categories, palette):
        vals = [sft_counts[cat], nomask_counts[cat]]
        ax.bar(["masked SFT", "no-mask SFT"], vals, bottom=bottom, label=cat, color=color)
        bottom += np.array(vals)
    ax.set_title("Explain task outcomes (34 prompts)", fontsize=14, weight="bold")
    ax.set_ylabel("count")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(figs["explain"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    figs["train"] = FIGURES / "lab11_train_loss.png"
    sft_log = read_train_log(ANSWERS / "logs" / "sft_full_runlog.jsonl")
    nomask_log = read_train_log(ANSWERS / "logs" / "nomask_full_runlog.jsonl")
    fig, ax1 = plt.subplots(figsize=(9.6, 4.8))
    ax1.plot([r["step"] for r in sft_log], [r["loss"] for r in sft_log], marker="o", label="masked loss", color=COLORS["masked SFT"])
    ax1.plot([r["step"] for r in nomask_log], [r["loss"] for r in nomask_log], marker="o", label="no-mask loss", color=COLORS["no-mask SFT"])
    ax1.set_title("Training diagnostics (loss scales are not comparable)", fontsize=14, weight="bold")
    ax1.set_xlabel("optimizer step")
    ax1.set_ylabel("logged train loss")
    ax1.grid(alpha=0.22)
    ax1.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(figs["train"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    return figs


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" if i == 0 else "---:" for i in range(len(headers))) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def html_table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "\n".join(
        "<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def code_block(text: str) -> str:
    return "```text\n" + wrap_code(text) + "\n```"


def html_code(text: str) -> str:
    return "<pre>" + escape(wrap_code(text)) + "</pre>"


def prior_lab_appendix_rows() -> list[list[str]]:
    return [
        [
            "Lab 1",
            "Gates and attention solve different sequence bottlenecks.",
            "RNN N=128 delayed-memory accuracy was 35.9%, while LSTM and GRU both reached 99.4%. In the reversal task, no-attention seq2seq fell to 0.0% exact match at length 30, while attention reached 51.4%.",
            "Lab 11 treats instruction following as a boundary-control problem: the model must preserve the prompt intent and retrieve the right output structure instead of drifting into prose.",
        ],
        [
            "Lab 2",
            "Training loss can be misleading when the mask is wrong.",
            "Removing the decoder causal mask lowered training loss (0.0030 vs 0.0169) but greedy validation accuracy collapsed from 97.1% to 0.0%. Residual connections, not FFN alone, prevented rank collapse.",
            "This motivates using held-out generation metrics rather than SFT train loss to judge the mask ablation.",
        ],
        [
            "Lab 3",
            "Correct objectives and residual/norm structure are load-bearing for GPT-style models.",
            "The unshifted-loss bug reached val loss 0.0077 but generated repeated junk, while the shifted objective gave meaningful proto-English. Pre-norm residual GPT achieved val loss 1.57 vs 3.35 without residuals.",
            "Lab 11 follows the same rule: low loss is not enough; the generated artifact must satisfy the instruction.",
        ],
        [
            "Lab 4",
            "Architecture and objective decide which tasks a Transformer is good at.",
            "BERT and GPT tied on SST-2 fine-tuning (87.0% vs 87.4%), but BERT dominated token-level NER (90.3 F1 vs GPT 68.5 F1). GPT retained the natural generation interface.",
            "This frames why a pretrained base LM can already answer simple labels, yet still fail strict artifact-generation tasks before SFT.",
        ],
        [
            "Lab 5",
            "Pipeline diagnostics determine whether metrics are comparable.",
            "Raw CE loss ranked tokenizers in the opposite order from bits-per-byte: char loss 2.1403 looked best, but BPE-4000 had the best BPB at 2.1249. Resume and LR-schedule bugs also changed metrics for the wrong reasons.",
            "Lab 11 therefore reports deterministic eval metrics, separates masked/no-mask loss scales, and documents scorer caveats.",
        ],
    ]


def render_report(
    generations: dict[str, list[evals.Generation]],
    constrained: dict[str, float],
    overall: dict[str, dict[str, float]],
    per_task: dict[str, dict[str, float]],
    figs: dict[str, Path],
) -> tuple[str, str]:
    main_rows = [
        [
            model,
            f"{constrained[model]:.3f}",
            f"{overall[model]['format']:.3f}",
            f"{overall[model]['direct']:.3f}",
            f"{overall[model]['words']:.1f}",
        ]
        for model in MODEL_ORDER
    ]
    task_rows = [
        [
            task,
            f"{per_task[task]['base']:.3f}",
            f"{per_task[task]['masked SFT']:.3f}",
            f"{per_task[task]['no-mask SFT']:.3f}",
        ]
        for task in TASK_ORDER
    ]
    leaks = prompt_leak_counts(generations)
    all_words = full_avg_words(generations)
    sft_explain = explain_breakdown(generations, "masked SFT")
    nomask_explain = explain_breakdown(generations, "no-mask SFT")
    appendix_rows = prior_lab_appendix_rows()

    extract_case = find_case(generations, "Extract the learning rate and batch size")
    rewrite_case = find_case(generations, "Rewrite in eight words or fewer, keeping the meaning: The experiment is interesting")
    explain_case = find_case(generations, "Give exactly three bullets explaining what gradient accumulation trades")
    steps_case = find_case(generations, "List exactly three numbered steps to add early stopping")

    md = f"""# Lab 11 Report: Supervised Fine-Tuning for Instruction Following

## Report Question

> What did supervised fine-tuning actually change in a pretrained Qwen2.5-3B base model, and did response-only loss masking matter?

## Thesis

SFT did not mainly add new knowledge. It taught the base model to emit the requested artifact and stop. On a 200-prompt frozen eval set, constrained format compliance rose from **{constrained['base']:.3f}** to **{constrained['masked SFT']:.3f}** after masked SFT. The no-mask ablation was close (**{constrained['no-mask SFT']:.3f}**), so the honest mask conclusion is modest: response-only masking gives a narrow headline edge and better exact enumerated structure, but it is not the difference between total success and failure.

## Experimental Setup

- Base model: `Qwen/Qwen2.5-3B` pretrained model, evaluated with the same `### Instruction / ### Response` template used for training.
- Training set: 1,700 instruction/response pairs: Dolly-style examples, synthetic constrained-format tasks, and distilled examples.
- Masked SFT: 3 epochs, effective batch 32, learning rate `1e-5`, 3% warmup, cosine decay, gradient clipping at 1.0, response-only loss.
- No-mask ablation: same recipe, but loss is computed on prompt plus response tokens.
- Eval set: 200 unique frozen prompts; 186 are rule-checkable and form the headline metric. `tone` is reserved for Lab13 and excluded.
- Scorer: deterministic rules only; no model-as-judge. Rules check bare JSON, exact enumeration, `key: value` extraction, exact numbered steps, no prose around single-token answers, and real compression.

![Headline metrics]({figs['headline'].relative_to(ANSWERS)})

## Main Results

{md_table(['model', 'constrained compliance', 'overall format', 'direct answer', 'avg words'], main_rows)}

Two patterns matter. First, both SFT variants eliminate continuation behavior: prompt-leak markers go from **{leaks['base']}/200** for base to **{leaks['masked SFT']}/200** for masked SFT and **{leaks['no-mask SFT']}/200** for no-mask. Second, responses get shorter: all-generation average length drops from **{all_words['base']:.1f}** words to **{all_words['masked SFT']:.1f}** and **{all_words['no-mask SFT']:.1f}**.

![Prompt leak]({figs['leak'].relative_to(ANSWERS)})

![Response words]({figs['words'].relative_to(ANSWERS)})

## Per-Task Breakdown

{md_table(['task', 'base', 'masked SFT', 'no-mask SFT'], task_rows)}

![Per-task compliance]({figs['per_task'].relative_to(ANSWERS)})

![Per-task gain]({figs['delta'].relative_to(ANSWERS)})

The strongest base failures are structural, not semantic. The base model already handles single-token `classify` and `yesno` controls, and is strong on JSON and numbered steps. It fails hardest when it must produce only a structured artifact: `extract` is **{per_task['extract']['base']:.3f}** for base and **{per_task['extract']['masked SFT']:.3f}** after masked SFT; `explain` rises from **{per_task['explain']['base']:.3f}** to **{per_task['explain']['masked SFT']:.3f}** but remains only partially learned.

## Mask Ablation

The response-only mask helps, but mildly. Masked SFT leads the headline by **{constrained['masked SFT'] - constrained['no-mask SFT']:.3f}**. The difference is task-dependent:

- Masked SFT is better on exact enumerated structure: `explain` **{per_task['explain']['masked SFT']:.3f}** vs **{per_task['explain']['no-mask SFT']:.3f}**, and `steps` **{per_task['steps']['masked SFT']:.3f}** vs **{per_task['steps']['no-mask SFT']:.3f}**.
- No-mask is better on strict extraction: `extract` **{per_task['extract']['no-mask SFT']:.3f}** vs **{per_task['extract']['masked SFT']:.3f}**.
- Train loss is not the comparison metric because masked loss is averaged over response tokens only, while no-mask loss is averaged over prompt plus response tokens.

![Explain breakdown]({figs['explain'].relative_to(ANSWERS)})

![Training diagnostics]({figs['train'].relative_to(ANSWERS)})

The `explain` breakdown shows why masked SFT wins there. Out of 34 prompts, masked SFT produces {sft_explain['dash bullets'] + sft_explain['numbered list']} correct enumerations, while no-mask produces {nomask_explain['dash bullets'] + nomask_explain['numbered list']}. No-mask more often slides back into prose.

## Case Studies

### Case 1: Extract — base knows the answer but does not stop

Instruction:

{code_block(extract_case.instruction)}

Base:

{code_block(extract_case.base)}

Masked SFT:

{code_block(extract_case.sft)}

No-mask SFT:

{code_block(extract_case.nomask or '')}

The base answer contains the right values, but wraps them in a procedure and truncates before producing the clean artifact. Both SFT models emit the two requested key-value lines and stop.

### Case 2: Rewrite — from echoing to compression

Instruction:

{code_block(rewrite_case.instruction)}

Base:

{code_block(rewrite_case.base)}

Masked SFT:

{code_block(rewrite_case.sft)}

No-mask SFT:

{code_block(rewrite_case.nomask or '')}

The base output is a near-echo and violates the eight-word limit. Both SFT variants learn actual compression.

### Case 3: Explain — masked SFT improves structure, but does not solve it

Instruction:

{code_block(explain_case.instruction)}

Base:

{code_block(explain_case.base)}

Masked SFT:

{code_block(explain_case.sft)}

No-mask SFT:

{code_block(explain_case.nomask or '')}

This task is the honest partial success. Masked SFT follows the exact three-bullet constraint here; no-mask reverts to prose. Across all explain prompts, masked still fails 17/34 cases, so this should be reported as partial learning rather than solved.

### Case 4: Steps — no-mask can lose exact-count control

Instruction:

{code_block(steps_case.instruction)}

Masked SFT:

{code_block(steps_case.sft)}

No-mask SFT:

{code_block(steps_case.nomask or '')}

The no-mask model produces six steps for a three-step prompt. This single failure explains the `steps` gap.

## Scoring and Validity Notes

- The headline uses only the 186 rule-checkable prompts. Unconstrained `critique`, `uncertainty`, and Lab13 `tone` prompts are excluded from the headline.
- `explain` accepts dash bullets and numbered lists because the constraint is the number of points, not the marker glyph.
- `extract` requires every output line to be `key: value` and requires output keys to match the requested fields using a small synonym set.
- The eval set was expanded to 200 unique prompts after the first baseline exposed repeated prompts and weak scorer resolution.
- The checkpoints remain on the remote A100 workspace; the report uses local generation logs and deterministic re-scoring.

## Conclusion

Lab 11 supports a precise claim: SFT strongly improves constrained instruction following by teaching the model to stop at the requested output boundary. The base model often knows the answer but emits prose, procedures, or prompt continuations. Masked SFT produces clean artifacts much more reliably. Response-only masking is a good default, but in this small run its advantage over no-mask is narrow and task-dependent rather than uniformly dominant.

## Appendix A: Prior Lab Results Used as Context

The interpretation above follows the empirical pattern established in the earlier labs: architecture and training details can look minor, but they decide whether a model is solving the intended task. The appendix summarizes the prior lab results that shaped the Lab 11 evaluation protocol.

{md_table(['lab', 'prior result', 'evidence from earlier report', 'connection to Lab 11'], appendix_rows)}

These earlier results are why Lab 11 emphasizes held-out generation behavior over training loss. The main report therefore uses deterministic rule-based scoring, per-task breakdowns, prompt-leak counts, and case studies rather than relying on one aggregate loss curve.
"""

    css = """
    @page { size: Letter; margin: 0.62in; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #17202a; line-height: 1.42; font-size: 10.2pt; }
    h1 { font-size: 25pt; margin: 0 0 0.25in; color: #102a43; }
    h2 { font-size: 15pt; margin: 0.22in 0 0.10in; color: #12395b; border-bottom: 1px solid #d7dee8; padding-bottom: 0.04in; break-after: avoid; }
    h3 { font-size: 12pt; margin: 0.18in 0 0.07in; color: #1f4b6e; break-after: avoid; }
    p, li { font-size: 10.2pt; }
    blockquote { margin: 0.08in 0 0.14in; padding: 0.08in 0.14in; border-left: 4px solid #2574a9; background: #f3f7fb; }
    table { width: 100%; border-collapse: collapse; margin: 0.10in 0 0.16in; font-size: 8.8pt; }
    th { background: #edf3f8; color: #102a43; font-weight: 700; }
    th, td { border: 1px solid #cbd6e2; padding: 4px 5px; vertical-align: top; }
    td:not(:first-child), th:not(:first-child) { text-align: right; }
    img { width: 100%; margin: 0.08in 0 0.16in; page-break-inside: avoid; }
    pre { background: #f6f8fa; border: 1px solid #d8dee9; border-radius: 4px; padding: 7px 8px; white-space: pre-wrap; font-family: "DejaVu Sans Mono", monospace; font-size: 7.6pt; line-height: 1.30; page-break-inside: avoid; }
    code { font-family: "DejaVu Sans Mono", monospace; font-size: 0.92em; }
    .note { color: #506070; font-size: 9pt; }
    """

    def img(name: str) -> str:
        return f'<img src="{figs[name].resolve().as_uri()}" alt="{escape(name)}">'

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Lab 11 Report</title>
<style>{css}</style>
</head>
<body>
<h1>Lab 11 Report: Supervised Fine-Tuning for Instruction Following</h1>
<h2>Report Question</h2>
<blockquote>What did supervised fine-tuning actually change in a pretrained Qwen2.5-3B base model, and did response-only loss masking matter?</blockquote>
<h2>Thesis</h2>
<p>SFT did not mainly add new knowledge. It taught the base model to emit the requested artifact and stop. On a 200-prompt frozen eval set, constrained format compliance rose from <strong>{constrained['base']:.3f}</strong> to <strong>{constrained['masked SFT']:.3f}</strong> after masked SFT. The no-mask ablation was close (<strong>{constrained['no-mask SFT']:.3f}</strong>), so the honest mask conclusion is modest: response-only masking gives a narrow headline edge and better exact enumerated structure, but it is not the difference between total success and failure.</p>
<h2>Experimental Setup</h2>
<ul>
<li>Base model: <code>Qwen/Qwen2.5-3B</code>, evaluated with the same <code>### Instruction / ### Response</code> template used for training.</li>
<li>Training set: 1,700 instruction/response pairs: Dolly-style examples, synthetic constrained-format tasks, and distilled examples.</li>
<li>Masked SFT: 3 epochs, effective batch 32, learning rate <code>1e-5</code>, 3% warmup, cosine decay, gradient clipping at 1.0, response-only loss.</li>
<li>No-mask ablation: same recipe, but loss is computed on prompt plus response tokens.</li>
<li>Eval set: 200 unique frozen prompts; 186 are rule-checkable and form the headline metric. <code>tone</code> is reserved for Lab13 and excluded.</li>
</ul>
{img('headline')}
<h2>Main Results</h2>
{html_table(['model', 'constrained compliance', 'overall format', 'direct answer', 'avg words'], main_rows)}
<p>Both SFT variants eliminate continuation behavior: prompt-leak markers go from <strong>{leaks['base']}/200</strong> for base to <strong>{leaks['masked SFT']}/200</strong> for masked SFT and <strong>{leaks['no-mask SFT']}/200</strong> for no-mask. Responses also get shorter: all-generation average length drops from <strong>{all_words['base']:.1f}</strong> words to <strong>{all_words['masked SFT']:.1f}</strong> and <strong>{all_words['no-mask SFT']:.1f}</strong>.</p>
{img('leak')}
{img('words')}
<h2>Per-Task Breakdown</h2>
{html_table(['task', 'base', 'masked SFT', 'no-mask SFT'], task_rows)}
{img('per_task')}
{img('delta')}
<p>The strongest base failures are structural, not semantic. The base model already handles single-token controls and is strong on JSON and numbered steps. It fails hardest when it must produce only a structured artifact.</p>
<h2>Mask Ablation</h2>
<p>The response-only mask helps, but mildly. Masked SFT leads the headline by <strong>{constrained['masked SFT'] - constrained['no-mask SFT']:.3f}</strong>. Masked SFT is better on <code>explain</code> and <code>steps</code>; no-mask is better on strict <code>extract</code>. Train loss is diagnostic only because the loss denominators differ.</p>
{img('explain')}
{img('train')}
<p>The <code>explain</code> breakdown shows why masked SFT wins there. Out of 34 prompts, masked SFT produces {sft_explain['dash bullets'] + sft_explain['numbered list']} correct enumerations, while no-mask produces {nomask_explain['dash bullets'] + nomask_explain['numbered list']}.</p>
<h2>Case Studies</h2>
<h3>Case 1: Extract -- base knows the answer but does not stop</h3>
<p><strong>Instruction</strong></p>{html_code(extract_case.instruction)}
<p><strong>Base</strong></p>{html_code(extract_case.base)}
<p><strong>Masked SFT</strong></p>{html_code(extract_case.sft)}
<p><strong>No-mask SFT</strong></p>{html_code(extract_case.nomask or '')}
<p>The base answer contains the right values, but wraps them in a procedure and truncates before producing the clean artifact. Both SFT models emit the requested key-value lines and stop.</p>
<h3>Case 2: Rewrite -- from echoing to compression</h3>
<p><strong>Instruction</strong></p>{html_code(rewrite_case.instruction)}
<p><strong>Base</strong></p>{html_code(rewrite_case.base)}
<p><strong>Masked SFT</strong></p>{html_code(rewrite_case.sft)}
<p><strong>No-mask SFT</strong></p>{html_code(rewrite_case.nomask or '')}
<h3>Case 3: Explain -- masked SFT improves structure, but does not solve it</h3>
<p><strong>Instruction</strong></p>{html_code(explain_case.instruction)}
<p><strong>Base</strong></p>{html_code(explain_case.base)}
<p><strong>Masked SFT</strong></p>{html_code(explain_case.sft)}
<p><strong>No-mask SFT</strong></p>{html_code(explain_case.nomask or '')}
<p>This task is the honest partial success. Masked SFT follows the exact three-bullet constraint here; no-mask reverts to prose. Across all explain prompts, masked still fails 17/34 cases.</p>
<h3>Case 4: Steps -- no-mask can lose exact-count control</h3>
<p><strong>Instruction</strong></p>{html_code(steps_case.instruction)}
<p><strong>Masked SFT</strong></p>{html_code(steps_case.sft)}
<p><strong>No-mask SFT</strong></p>{html_code(steps_case.nomask or '')}
<h2>Scoring and Validity Notes</h2>
<ul>
<li>The headline uses only the 186 rule-checkable prompts. Unconstrained <code>critique</code>, <code>uncertainty</code>, and Lab13 <code>tone</code> prompts are excluded.</li>
<li><code>explain</code> accepts dash bullets and numbered lists because the constraint is the number of points, not the marker glyph.</li>
<li><code>extract</code> requires every output line to be <code>key: value</code> and requires output keys to match the requested fields using a small synonym set.</li>
<li>The eval set was expanded to 200 unique prompts after the first baseline exposed repeated prompts and weak scorer resolution.</li>
</ul>
<h2>Conclusion</h2>
<p>Lab 11 supports a precise claim: SFT strongly improves constrained instruction following by teaching the model to stop at the requested output boundary. The base model often knows the answer but emits prose, procedures, or prompt continuations. Masked SFT produces clean artifacts much more reliably. Response-only masking is a good default, but in this small run its advantage over no-mask is narrow and task-dependent rather than uniformly dominant.</p>
<h2>Appendix A: Prior Lab Results Used as Context</h2>
<p>The interpretation above follows the empirical pattern established in the earlier labs: architecture and training details can look minor, but they decide whether a model is solving the intended task. The appendix summarizes the prior lab results that shaped the Lab 11 evaluation protocol.</p>
{html_table(['lab', 'prior result', 'evidence from earlier report', 'connection to Lab 11'], appendix_rows)}
<p>These earlier results are why Lab 11 emphasizes held-out generation behavior over training loss. The main report therefore uses deterministic rule-based scoring, per-task breakdowns, prompt-leak counts, and case studies rather than relying on one aggregate loss curve.</p>
</body>
</html>"""
    return md, html


def main() -> None:
    generations = load_generations()
    rows = evaluate(generations)
    constrained = constrained_summary(rows)
    overall = overall_summary(rows)
    per_task = per_task_summary(rows)
    figs = build_figures(rows, generations, constrained, overall, per_task)
    md, html = render_report(generations, constrained, overall, per_task, figs)

    ANSWERS.mkdir(parents=True, exist_ok=True)
    (ANSWERS / "report.md").write_text(md)
    (ANSWERS / "report.html").write_text(html)
    HTML(filename=str(ANSWERS / "report.html")).write_pdf(str(ANSWERS / "report.pdf"))

    print(f"Wrote {ANSWERS / 'report.md'}")
    print(f"Wrote {ANSWERS / 'report.html'}")
    print(f"Wrote {ANSWERS / 'report.pdf'}")


if __name__ == "__main__":
    main()
