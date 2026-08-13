"""
Lab 11 -- Data (four-source instruction pipeline)
=================================================
Fully provided. Assembles the unified SFT dataset from four sources that mirror
Ch11's data-collection taxonomy:

  dolly     : open-source human-written (Databricks Dolly 15k subset, CC BY-SA 3.0)
  template  : self-generated, rule-checkable format tasks
  distill   : Llama-3.1-8B-Instruct demonstrations (teaching-demo only)
  eval      : human-written held-out, FROZEN canonical eval set (never trained on)

Unified record schema:
  {"instruction", "response", "source", "task_type"}

NOTE: skeleton. Source loaders are stubbed; Milestone 2 fills them in.
"""

from dataclasses import dataclass, asdict
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

# Target counts (see README). Dolly stays the quantity backbone; distill is a
# small teaching-demo supplement only.
TARGET_COUNTS = {"dolly": 1000, "template": 400, "distill": 300, "eval": 200}


@dataclass
class Record:
    instruction: str
    response: str
    source: str      # dolly | template | distill | eval
    task_type: str   # explain|debug|format|critique|uncertainty|classify|extract|rewrite|qa|tone


VALID_SOURCES = {"dolly", "template", "distill", "eval"}
VALID_TASK_TYPES = {
    "explain",
    "debug",
    "format",
    "critique",
    "uncertainty",
    "classify",
    "extract",
    "rewrite",
    "qa",
    "tone",
    "yesno",
    "steps",
}


DOLLY_TASK_MAP = {
    "brainstorming": "explain",
    "classification": "classify",
    "closed_qa": "qa",
    "creative_writing": "rewrite",
    "general_qa": "qa",
    "information_extraction": "extract",
    "open_qa": "qa",
    "summarization": "rewrite",
}


def _require_text(value: object, field: str, line: int | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        where = f" on line {line}" if line is not None else ""
        raise ValueError(f"missing non-empty {field}{where}")
    return value.strip()


def _record_from_dict(raw: dict, default_source: str | None = None, line: int | None = None) -> Record:
    source = raw.get("source", default_source)
    record = Record(
        instruction=_require_text(raw.get("instruction"), "instruction", line),
        response=_require_text(raw.get("response"), "response", line),
        source=_require_text(source, "source", line),
        task_type=_require_text(raw.get("task_type"), "task_type", line),
    )
    if record.source not in VALID_SOURCES:
        raise ValueError(f"invalid source {record.source!r}")
    if record.task_type not in VALID_TASK_TYPES:
        raise ValueError(f"invalid task_type {record.task_type!r}")
    return record


def read_jsonl(path: Path, default_source: str | None = None) -> list[Record]:
    records: list[Record] = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on line {line_no}: {exc}") from exc
        records.append(_record_from_dict(raw, default_source=default_source, line=line_no))
    return records


def write_jsonl(records: list[Record], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for record in records:
            f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def load_dolly(n: int, path: Path | None = None) -> list[Record]:
    """Subset + clean Databricks Dolly 15k into Record schema."""
    if path is not None and path.exists():
        return read_jsonl(path, default_source="dolly")[:n]

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "datasets is required to fetch Dolly. Install dependencies or pass a local JSONL path."
        ) from exc

    dataset = load_dataset("databricks/databricks-dolly-15k", split="train")
    records: list[Record] = []
    for row in dataset:
        instruction = row["instruction"].strip()
        context = (row.get("context") or "").strip()
        if context:
            instruction = f"{instruction}\n\nInput:\n{context}"
        response = row["response"].strip()
        category = (row.get("category") or "open_qa").strip()
        task_type = DOLLY_TASK_MAP.get(category, "qa")
        records.append(Record(instruction, response, "dolly", task_type))
        if len(records) >= n:
            break
    return records


def _template_json_records() -> list[Record]:
    """Format task: report a single measurement as a strict JSON object.

    Variety comes from real (metric, value) combinations; `status` is a
    rule-derived label so every row is rule-checkable and content-distinct.
    """
    metrics = [
        ("validation_loss", [2.41, 1.93, 1.42, 1.08, 0.96, 0.71, 0.55], lambda v: "high" if v > 1.0 else "low"),
        ("format_compliance", [0.41, 0.55, 0.68, 0.74, 0.82, 0.90, 0.97], lambda v: "pass" if v >= 0.8 else "fail"),
        ("direct_answer_rate", [0.38, 0.49, 0.60, 0.71, 0.80, 0.88], lambda v: "pass" if v >= 0.7 else "fail"),
        ("gpu_memory_gb", [18, 36, 54, 67, 74, 79, 83], lambda v: "ok" if v <= 80 else "over"),
        ("tokens_per_second", [6, 12, 19, 24, 31, 44], lambda v: "fast" if v >= 20 else "slow"),
        ("seed_variance", [0.004, 0.012, 0.031, 0.058, 0.084], lambda v: "stable" if v < 0.05 else "noisy"),
        ("response_length_words", [12, 24, 33, 41, 58, 72], lambda v: "ok" if v <= 40 else "long"),
        ("duplicate_rows", [0, 7, 22, 48, 130], lambda v: "clean" if v == 0 else "dirty"),
        ("epochs_trained", [1, 2, 3, 4, 6], lambda v: "short" if v <= 2 else "long"),
        ("train_eval_overlap", [0, 1, 4, 12, 30], lambda v: "clean" if v == 0 else "leak"),
        ("warmup_steps", [0, 20, 50, 100, 200], lambda v: "none" if v == 0 else "set"),
        ("grad_norm", [0.3, 0.8, 1.5, 4.2, 9.6], lambda v: "ok" if v <= 2.0 else "spiking"),
        ("eval_coverage", [0.45, 0.58, 0.66, 0.77, 0.85, 0.93], lambda v: "pass" if v >= 0.7 else "fail"),
        ("checkpoint_size_gb", [3, 6, 12, 24, 48], lambda v: "small" if v <= 12 else "large"),
        ("unique_train_rows", [320, 880, 1306, 1700, 4200], lambda v: "thin" if v < 1000 else "ok"),
    ]
    out: list[Record] = []
    for name, values, rule in metrics:
        for v in values:
            out.append(Record(
                f"Return a JSON object with fields metric, value, and status for the measurement: {name} = {v}.",
                json.dumps({"metric": name, "value": v, "status": rule(v)}, separators=(",", ":")),
                "template",
                "format",
            ))
    return out


def _template_bullet_records() -> list[Record]:
    """Format task: emit exactly k bullet points. Variety from topic x k."""
    topics = [
        ("a failed training run", ["Check whether the loss is finite.", "Check the learning rate and batch size.", "Inspect a few input and label pairs.", "Confirm the data actually loaded."]),
        ("unstable validation loss", ["Compare train and validation loss.", "Lower the learning rate.", "Rerun with another seed.", "Plot the loss curve over steps."]),
        ("malformed JSON outputs", ["Print the raw generations.", "Validate with a JSON parser.", "Tighten the output instruction.", "Retry only the malformed rows."]),
        ("slow inference", ["Measure tokens per second.", "Check batch size and sequence length.", "Confirm the model is on the GPU.", "Disable unused logging in the loop."]),
        ("a weak ablation result", ["Report the baseline first.", "Add a second random seed.", "Compare both metrics and examples.", "State the size of the gap."]),
        ("suspected data leakage", ["Search for eval prompts in the train data.", "Compare exact instruction-response pairs.", "Freeze the eval split.", "Re-run the overlap check after edits."]),
        ("poor instruction following", ["Check the prompt formatting.", "Inspect the response-only labels.", "Compare base and tuned outputs.", "Read a sample of failures by hand."]),
        ("a noisy metric table", ["Show the spread across seeds.", "Keep the eval set fixed.", "Avoid claims from a single run.", "Round to a sensible precision."]),
        ("an out-of-memory crash", ["Read the exact error line.", "Reduce the batch size.", "Shorten the maximum sequence length.", "Check for an unintended full-precision load."]),
        ("a checkpoint worse than baseline", ["Re-evaluate on the frozen set.", "Compare a few generations side by side.", "Lower the learning rate and retry.", "Verify the right checkpoint was loaded."]),
        ("overfitting after one epoch", ["Track validation metric per epoch.", "Save the best checkpoint, not the last.", "Add light regularization.", "Reduce the number of epochs."]),
        ("a stalled data loader", ["Check the file path exists.", "Print the first parsed record.", "Confirm the schema fields are present.", "Reduce the worker count."]),
        ("an unreproducible result", ["Fix and log every random seed.", "Record the exact config used.", "Pin the library versions.", "Save a data manifest."]),
        ("a misleading loss curve", ["Separate train and eval loss.", "Confirm the averaging window.", "Check the masking before reading it.", "Inspect outputs, not only the number."]),
        ("a tokenizer mismatch", ["Print the special tokens.", "Confirm the chat template is applied.", "Check for a double BOS token.", "Decode one batch to read it back."]),
        ("a flaky eval script", ["Re-run on the same fixed split.", "Log the per-example scores.", "Check for missing output fields.", "Handle malformed generations gracefully."]),
        ("a learning-rate that is too high", ["Watch for a loss that spikes or diverges.", "Lower the rate by an order of magnitude.", "Add a short warmup.", "Re-check after a few hundred steps."]),
        ("a distillation run", ["Apply the teacher's chat template.", "Keep the answers short and plain.", "Strip pleasantries from the output.", "Sync the results back to local storage."]),
        ("a class-imbalanced dataset", ["Count examples per task type.", "Compare the source mix to the target.", "Decide whether to rebalance.", "Record the final mix in a manifest."]),
        ("a suspiciously high base score", ["Re-read the metric definition.", "Check whether the metric is too lenient.", "Inspect a few base generations.", "Compare against the tuned model."]),
        ("a model that ignores length limits", ["Add an explicit length constraint.", "Inspect the longest outputs.", "Tighten the prompt wording.", "Re-measure the average length."]),
        ("an unverified mask", ["Print which tokens are set to -100.", "Confirm prompt tokens are ignored.", "Confirm response tokens are kept.", "Run a forward pass before training."]),
    ]
    out: list[Record] = []
    for topic, bullets in topics:
        for k in (2, 3, 4):
            out.append(Record(
                f"Give exactly {k} bullet points for checking {topic}.",
                "\n".join(f"- {b}" for b in bullets[:k]),
                "template",
                "format",
            ))
    return out


def _template_classify_records() -> list[Record]:
    """Classify task. Variety from combinatorial bug/question/result phrasings."""
    out: list[Record] = []
    artifacts = [
        "training script", "eval job", "data loader", "generation step",
        "tokenizer setup", "checkpoint loader", "manifest writer", "metric reporter",
    ]
    failures = [
        "crashes with CUDA out of memory",
        "raises a missing-field error",
        "stops before writing any output",
        "hangs without finishing",
        "fails when distill.jsonl is absent",
        "exits with a shape-mismatch error",
        "produces an empty file",
    ]
    for art in artifacts:
        for fail in failures:
            out.append(Record(
                f"Classify this message as bug, question, or result: The {art} {fail}.",
                "bug",
                "template",
                "classify",
            ))
    questions = [
        "Why does masking prompt tokens matter?",
        "Should I compare the no-mask run on the same frozen eval set?",
        "What does response-only loss optimize?",
        "Why keep the eval set frozen across checkpoints?",
        "How many seeds make an ablation trustworthy?",
        "Does a stronger teacher always help distillation?",
        "Why inspect generations instead of only the loss?",
        "When should I save a checkpoint during training?",
        "Why does a double BOS token degrade generation?",
        "How do I know the chat template was applied?",
    ]
    for q in questions:
        out.append(Record(
            f"Classify this message as bug, question, or result: {q}",
            "question",
            "template",
            "classify",
        ))
    result_metrics = [
        "JSON compliance", "direct-answer rate", "format compliance",
        "validation accuracy", "instruction coverage", "format-pass rate",
    ]
    pairs = [("42%", "81%"), ("55%", "73%"), ("60%", "88%"), ("38%", "70%"), ("64%", "92%")]
    for m in result_metrics:
        for a, b in pairs:
            out.append(Record(
                f"Classify this message as bug, question, or result: The {m} improved from {a} to {b}.",
                "result",
                "template",
                "classify",
            ))
    return out


def _template_extract_records() -> list[Record]:
    """Extract task. Variety from numeric config combinations across schemas."""
    out: list[Record] = []
    for lr in ["1e-5", "2e-5", "3e-5", "5e-5", "7e-5", "1e-4", "2e-4"]:
        for bs in [4, 8, 16, 32, 64, 128]:
            out.append(Record(
                f"Extract the reported fields from: We trained with lr={lr} and batch_size={bs}.",
                f"learning_rate: {lr}\nbatch_size: {bs}",
                "template",
                "extract",
            ))
    for rank in [4, 8, 16, 32]:
        for alpha in [16, 32, 64]:
            out.append(Record(
                f"Extract the reported fields from: LoRA config rank={rank}, alpha={alpha}, dropout=0.05.",
                f"rank: {rank}\nalpha: {alpha}\ndropout: 0.05",
                "template",
                "extract",
            ))
    for seed in [0, 7, 13, 42]:
        for ml in [256, 512, 1024]:
            out.append(Record(
                f"Extract the reported fields from: The report says seed={seed}, max_length={ml}, temperature=0.2.",
                f"seed: {seed}\nmax_length: {ml}\ntemperature: 0.2",
                "template",
                "extract",
            ))
    for fmt in [0.62, 0.74, 0.82, 0.91]:
        for direct in [0.55, 0.68, 0.79]:
            out.append(Record(
                f"Extract the reported fields from: Eval summary format={fmt}, direct={direct}.",
                f"format: {fmt}\ndirect: {direct}",
                "template",
                "extract",
            ))
    for ga in [2, 4, 8, 16]:
        for micro in [1, 2, 4]:
            out.append(Record(
                f"Extract the reported fields from: Training used grad_accum={ga}, micro_batch={micro}, bf16=true.",
                f"grad_accum: {ga}\nmicro_batch: {micro}\nbf16: true",
                "template",
                "extract",
            ))
    for epochs in [1, 2, 3, 4]:
        for wd in ["0.0", "0.01", "0.1"]:
            out.append(Record(
                f"Extract the reported fields from: We used epochs={epochs}, weight_decay={wd}, scheduler=cosine.",
                f"epochs: {epochs}\nweight_decay: {wd}\nscheduler: cosine",
                "template",
                "extract",
            ))
    for il in [128, 256, 384, 512]:
        for rl in [32, 64, 128]:
            out.append(Record(
                f"Extract the reported fields from: The batch had input_len={il} and response_len={rl}.",
                f"input_len: {il}\nresponse_len: {rl}",
                "template",
                "extract",
            ))
    return out


def _template_rewrite_records() -> list[Record]:
    """Rewrite task: compress a verbose sentence. Genuinely distinct pairs."""
    pairs = [
        ("The model appears to be memorizing the training data and does not generalize well to validation examples.", "The model is overfitting and generalizes poorly."),
        ("The current output follows the requested format, although the answer is far too verbose.", "The format is correct, but the answer is too long."),
        ("The experiment looks promising but the evidence is not strong enough without a baseline to compare against.", "The result needs a baseline before it is convincing."),
        ("The ablation is useful, but the conclusion should acknowledge how noisy the measurements actually are.", "The ablation is useful, but the result is noisy."),
        ("The training script works, but the logging makes it genuinely hard to compare different runs.", "The script runs, but the logs are hard to compare."),
        ("The model answered the question correctly, but it also repeated most of the original instruction.", "The answer is relevant, but it repeats the prompt."),
        ("The evaluation table is readable enough, although the metric names really need clearer definitions.", "The table is readable, but the metrics need definitions."),
        ("The response is accurate, yet it completely ignores the requested bullet-point format.", "The answer is accurate but uses the wrong format."),
        ("We observed that lowering the learning rate made the training run noticeably more stable over time.", "A lower learning rate made training more stable."),
        ("The checkpoint saved at the final step is not necessarily the one with the best validation score.", "The last checkpoint is not always the best one."),
        ("After applying response-only masking, the model stopped copying the prompt back into its answer.", "Response-only masking stopped the model copying the prompt."),
        ("The distillation data is short and free of pleasantries, which keeps the fine-tuning update small.", "The distilled data is short and plain, keeping the update small."),
        ("The no-mask run reached a lower training loss but produced clearly worse instruction following.", "No-mask had lower loss but worse instruction following."),
        ("It would be premature to conclude the GPU is faulty before ruling out a too-large batch size.", "Don't blame the GPU before checking the batch size."),
        ("The frozen evaluation set lets us compare every checkpoint on exactly the same prompts each time.", "The frozen eval set keeps checkpoints comparable."),
        ("The teacher model is larger and follows instructions more reliably than the smaller student model.", "The teacher is larger and follows instructions better than the student."),
        ("Reporting a single run without any measure of variance makes the comparison hard to trust.", "A single run without variance is hard to trust."),
        ("The JSON parser failed because the generation included extra prose around the actual object.", "Extra prose around the JSON broke the parser."),
        ("Increasing the number of seeds gave us a much clearer picture of how stable the result was.", "More seeds clarified how stable the result was."),
        ("The manifest records the real source and task mix, not the idealized numbers we hoped for.", "The manifest records the real data mix, not the planned one."),
        ("The base model continues the prompt as text instead of treating it as an instruction to follow.", "The base model continues the prompt instead of following it."),
        ("Even though the loss decreased steadily, the generated answers still ignored the format request.", "Loss fell, but the answers still ignored the format."),
        ("The duplicated rows quietly inflated the dataset size without adding any real diversity.", "Duplicate rows inflated the size without adding diversity."),
        ("We should sync the checkpoints back to local storage because the workspace is not persistent.", "Sync checkpoints to local storage; the workspace is not persistent."),
    ]
    return [
        Record(f"Rewrite this to be shorter: {long}", short, "template", "rewrite")
        for long, short in pairs
    ]


def _template_qa_records() -> list[Record]:
    """Short QA about lab concepts. Genuinely distinct question/answer pairs."""
    pairs = [
        ("why do we keep a validation set?", "A validation set estimates generalization on examples not used for training."),
        ("why mask prompt tokens during SFT?", "Masking prompt tokens trains the model on the answer, not on copying the input."),
        ("why keep the eval set frozen?", "A frozen eval set makes different checkpoints directly comparable."),
        ("why run a no-mask ablation?", "It shows how training on prompt tokens changes loss and instruction-following."),
        ("why inspect generations, not only loss?", "Loss can improve while outputs still ignore instructions or format constraints."),
        ("why save a data manifest?", "A manifest records the actual sources and task mix used in the run."),
        ("why use a stronger teacher?", "A stronger teacher gives cleaner demonstrations for the smaller student."),
        ("why avoid repeated template rows?", "Repeated rows overweight a few strings instead of teaching general patterns."),
        ("why apply the chat template for an instruct model?", "It wraps the prompt in the special tokens the instruct model was trained on."),
        ("why does a double BOS token hurt?", "It feeds an off-distribution prefix and mildly degrades generation quality."),
        ("what is the point of distillation here?", "It turns a stronger teacher's answers into short demonstrations for the student."),
        ("why keep distilled answers short?", "Short, plain answers keep the fine-tuning update small and on-task."),
        ("why compare against an upper reference?", "It shows how far the student is from an already instruction-tuned model."),
        ("why check train/eval overlap?", "Overlap leaks eval prompts into training and inflates the scores."),
        ("why report variance across seeds?", "One run can mislead; variance shows whether a gap is real."),
        ("what does format compliance measure?", "Whether the output obeys the requested structure, like valid JSON or k bullets."),
        ("why does base often echo the prompt?", "A base model continues text rather than answering an instruction."),
        ("why sync artifacts to local storage?", "A non-persistent workspace can be recycled and lose the checkpoints."),
        ("why prefer rule-based metrics here?", "Rule-based checks are deterministic and need no extra judge model."),
        ("why does masking change behavior, not just loss?", "It focuses the gradient on producing answers instead of reproducing prompts."),
        ("what is response-only loss?", "A loss computed only over response tokens, with prompt tokens ignored."),
        ("why is Dolly the quantity backbone?", "It supplies a large, varied set of human-written instruction examples."),
        ("why hold out tone prompts for later?", "Reusing the same frozen prompts keeps Lab13 comparisons apples-to-apples."),
        ("why verify masking before training?", "A wrong mask wastes the whole training run on the wrong tokens."),
    ]
    return [
        Record(f"Answer briefly: {q}", a, "template", "qa")
        for q, a in pairs
    ]


def make_template(n: int) -> list[Record]:
    """Generate n rule-checkable instruction tasks with genuine field variation.

    Each task type (JSON / bullet / classify / extract / rewrite / qa) is produced
    by a combinatorial generator so that every returned record is distinct in
    *content* -- no row is a copy of another with a synthetic "variant N" suffix.
    Records are interleaved round-robin across task types and truncated to n.
    """
    pools = [
        _template_json_records(),
        _template_bullet_records(),
        _template_classify_records(),
        _template_extract_records(),
        _template_rewrite_records(),
        _template_qa_records(),
    ]
    records: list[Record] = []
    seen: set[tuple[str, str]] = set()
    cursors = [0] * len(pools)
    exhausted = [False] * len(pools)
    while len(records) < n and not all(exhausted):
        for k, pool in enumerate(pools):
            if len(records) >= n:
                break
            advanced = False
            while cursors[k] < len(pool):
                rec = pool[cursors[k]]
                cursors[k] += 1
                key = (rec.instruction, rec.response)
                if key not in seen:
                    seen.add(key)
                    records.append(rec)
                    advanced = True
                    break
            if not advanced:
                exhausted[k] = True
    if len(records) < n:
        raise ValueError(
            f"make_template: pools yield only {len(records)} unique records, need {n}. "
            "Enlarge the combinatorial pools."
        )
    return records


def make_distill_prompts(n: int) -> list[dict[str, str]]:
    """Create response-free prompts for the Llama teacher distillation step."""
    topics = [
        "validation loss is unstable",
        "training loss decreases but accuracy is flat",
        "CUDA runs out of memory",
        "the JSON output has extra text",
        "a model ignores the requested bullet count",
        "an ablation result changes across random seeds",
        "a checkpoint performs worse than the baseline",
        "a dataset has duplicated examples",
        "the learning rate might be too high",
        "the evaluation script reports missing fields",
    ]
    label_sets = [
        ("bug", "question", "result"),
        ("success", "warning", "failure"),
        ("data", "model", "training"),
        ("format", "quality", "speed"),
    ]
    snippets = [
        "We trained with lr=3e-5, batch_size=8, and AdamW.",
        "The run used rank=16, alpha=32, and dropout=0.05.",
        "Validation accuracy moved from 71% to 73% after two epochs.",
        "The report says seed=7, beta=0.1, and max_length=512.",
        "The model produced fields issue, cause, and next_step.",
    ]
    rewrite_inputs = [
        "The experiment looks promising but the evidence is not strong enough without a baseline.",
        "The current output follows the requested format, although the answer is too verbose.",
        "The model probably overfits because train loss falls while validation metrics stay flat.",
        "The ablation is useful, but the conclusion should mention the noisy measurements.",
        "The training script works, but the logging makes it hard to compare runs.",
    ]
    questions = [
        "Why do we mask prompt tokens during supervised fine-tuning?",
        "What should I inspect first when validation loss is unstable?",
        "Why should an eval set stay frozen across experiments?",
        "What does a no-mask ablation test in an SFT lab?",
        "Why can format compliance improve while answer quality gets worse?",
    ]

    prompts: list[dict[str, str]] = []
    for topic in topics:
        prompts.append(
            {
                "instruction": f"Return a JSON object with fields issue, likely_cause, and next_step for this situation: {topic}.",
                "task_type": "format",
            }
        )
        prompts.append(
            {
                "instruction": f"Give exactly three concise bullets for debugging this situation: {topic}.",
                "task_type": "format",
            }
        )
        prompts.append(
            {
                "instruction": f"Explain in two sentences why this issue matters in a training run: {topic}.",
                "task_type": "explain",
            }
        )
        prompts.append(
            {
                "instruction": f"Briefly critique this experiment result: {topic}.",
                "task_type": "critique",
            }
        )
        prompts.append(
            {
                "instruction": f"The only observation is that {topic}. State what information is still missing before drawing a conclusion.",
                "task_type": "uncertainty",
            }
        )

    for labels in label_sets:
        label_text = ", ".join(labels)
        for topic in topics:
            prompts.append(
                {
                    "instruction": f"Classify this report as one of {label_text}: {topic}. Return only the label.",
                    "task_type": "classify",
                }
            )

    for snippet in snippets:
        prompts.append(
            {
                "instruction": f"Extract the hyperparameters from this note:\n{snippet}",
                "task_type": "extract",
            }
        )
        prompts.append(
            {
                "instruction": f"Convert this note into key-value lines:\n{snippet}",
                "task_type": "extract",
            }
        )

    for text in rewrite_inputs:
        prompts.append(
            {
                "instruction": f"Rewrite this in one concise sentence:\n{text}",
                "task_type": "rewrite",
            }
        )
        prompts.append(
            {
                "instruction": f"Rewrite this in a direct teaching style:\n{text}",
                "task_type": "rewrite",
            }
        )

    for question in questions:
        prompts.append({"instruction": f"Answer briefly: {question}", "task_type": "qa"})
        prompts.append({"instruction": f"Give a short teaching answer: {question}", "task_type": "qa"})

    audiences = [
        "a new ML student",
        "a lab partner",
        "a course autograder report",
        "a concise experiment note",
        "a debugging checklist",
    ]
    for audience in audiences:
        for topic in topics:
            prompts.append(
                {
                    "instruction": f"For {audience}, explain the likely cause of this issue in two short sentences: {topic}.",
                    "task_type": "explain",
                }
            )
            prompts.append(
                {
                    "instruction": f"For {audience}, give the first two debugging actions for this issue: {topic}.",
                    "task_type": "debug",
                }
            )
            prompts.append(
                {
                    "instruction": f"For {audience}, return JSON with fields observation and next_step for: {topic}.",
                    "task_type": "format",
                }
            )
            prompts.append(
                {
                    "instruction": f"For {audience}, state what conclusion would be premature from this observation: {topic}.",
                    "task_type": "uncertainty",
                }
            )

    by_task_type: dict[str, list[dict[str, str]]] = {}
    for prompt in prompts:
        by_task_type.setdefault(prompt["task_type"], []).append(prompt)

    task_order = [
        "format",
        "classify",
        "extract",
        "rewrite",
        "qa",
        "explain",
        "debug",
        "critique",
        "uncertainty",
    ]
    task_order += sorted(set(by_task_type) - set(task_order))
    interleaved: list[dict[str, str]] = []
    while any(by_task_type.values()):
        for task_type in task_order:
            bucket = by_task_type.get(task_type, [])
            if bucket:
                interleaved.append(bucket.pop(0))

    if n > len(interleaved):
        raise ValueError(f"requested {n} distill prompts, but only {len(interleaved)} are defined")
    return interleaved[:n]


def load_distill(path: Path = DATA_DIR / "distill.jsonl") -> list[Record]:
    """Load pre-generated Llama-8B distilled demonstrations from disk.

    Generation is a separate offline step (distill.py, run once on the VPS,
    rsync'd back immediately). This loader only reads the saved jsonl.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Generate Llama teacher demonstrations first, "
            "then rsync the jsonl back into labs/ch11/data/."
        )
    records = read_jsonl(path, default_source="distill")
    for record in records:
        if record.source != "distill":
            raise ValueError(f"distilled record has source={record.source!r}, expected 'distill'")
    return records


def load_eval(path: Path = DATA_DIR / "eval_frozen.jsonl", n: int = TARGET_COUNTS["eval"]) -> list[Record]:
    """Load the FROZEN canonical held-out eval set (reused by Lab 12 / Lab 13).

    Includes reserved Lab 13 tone/sentiment prompts so base -> SFT -> DPO are
    compared on one apples-to-apples set. Never include these in training.
    """
    if path.exists():
        return read_jsonl(path, default_source="eval")[:n]
    records = _default_eval_records(n)
    write_jsonl(records, path)
    return records


def _eval_json_only() -> list[Record]:
    """JSON-only format task: the instruction forbids any prose around the object.

    Base models typically answer the question in prose or wrap the JSON in
    fences/preamble; only a model that follows the format outputs a bare object.
    """
    # Style A: short yes/no-ish ML questions answered as {answer, confidence}
    # (or a few {verdict, reason} / {label, score} for field variety).
    qa = [
        ("answer", "confidence", "Can training loss alone prove a model improved?",
         {"answer": "No, you need held-out evaluation.", "confidence": "high"}),
        ("answer", "confidence", "Is a lower learning rate always better?",
         {"answer": "No, too low can stall training.", "confidence": "medium"}),
        ("answer", "confidence", "Does a larger batch size guarantee faster convergence?",
         {"answer": "No, it can hurt generalization.", "confidence": "medium"}),
        ("answer", "confidence", "Should hyperparameters be tuned on the test set?",
         {"answer": "No, that leaks and inflates results.", "confidence": "high"}),
        ("answer", "confidence", "Is accuracy a good metric for imbalanced classes?",
         {"answer": "No, prefer precision, recall, or F1.", "confidence": "high"}),
        ("verdict", "reason", "Did the run converge if loss plateaus at 2.0?",
         {"verdict": "unclear", "reason": "A plateau alone does not confirm convergence."}),
        ("verdict", "reason", "Is a 0.2% gain over baseline meaningful here?",
         {"verdict": "weak", "reason": "It may fall within run-to-run noise."}),
        ("label", "score", "Rate the evidence that the GPU is faulty given an OOM crash.",
         {"label": "insufficient", "score": "low"}),
        ("answer", "confidence", "Does early stopping prevent all overfitting?",
         {"answer": "No, it only limits it.", "confidence": "medium"}),
        ("answer", "confidence", "Can a fixed seed make CUDA fully deterministic by itself?",
         {"answer": "No, some kernels remain nondeterministic.", "confidence": "high"}),
        ("answer", "confidence", "Is more training data always helpful?",
         {"answer": "No, noisy or duplicated data can hurt.", "confidence": "medium"}),
        ("answer", "confidence", "Does a higher BLEU score always mean better translations?",
         {"answer": "No, BLEU misses meaning and fluency.", "confidence": "medium"}),
        ("answer", "confidence", "Should you trust a single benchmark run?",
         {"answer": "No, repeat with several seeds.", "confidence": "high"}),
        ("answer", "confidence", "Is a validation set used to update model weights?",
         {"answer": "No, only to monitor generalization.", "confidence": "high"}),
    ]
    # Style B: extract a single metric/value pair into {metric, value}. The
    # fields clause is terminated by a period before the numeric context so the
    # field parser never swallows the decimal point.
    numeric = [
        ("Report the final test accuracy, which was 0.91.", {"metric": "accuracy", "value": 0.91}),
        ("Report the validation F1, which was 0.84.", {"metric": "f1", "value": 0.84}),
        ("Report the perplexity, which was 12.3.", {"metric": "perplexity", "value": 12.3}),
        ("Report the final training loss, which was 1.47.", {"metric": "loss", "value": 1.47}),
        ("Report the BLEU score, which was 28.6.", {"metric": "bleu", "value": 28.6}),
        ("Report the recall, which was 0.77.", {"metric": "recall", "value": 0.77}),
        ("Report the precision, which was 0.88.", {"metric": "precision", "value": 0.88}),
        ("Report the exact-match score, which was 0.65.", {"metric": "exact_match", "value": 0.65}),
        ("Report the ROUGE-L score, which was 0.41.", {"metric": "rouge_l", "value": 0.41}),
        ("Report the throughput in tokens per second, which was 1200.", {"metric": "throughput", "value": 1200}),
        ("Report the latency in milliseconds, which was 35.", {"metric": "latency_ms", "value": 35}),
        ("Report the GPU memory in gigabytes, which was 41.", {"metric": "gpu_memory_gb", "value": 41}),
        ("Report the number of epochs completed, which was 5.", {"metric": "epochs", "value": 5}),
        ("Report the win rate against the baseline, which was 0.58.", {"metric": "win_rate", "value": 0.58}),
        ("Report the calibration error, which was 0.07.", {"metric": "ece", "value": 0.07}),
        ("Report the tokens-per-example mean, which was 64.", {"metric": "avg_tokens", "value": 64}),
    ]
    out = []
    for a, b, q, gold in qa:
        instr = (
            f"Return only a JSON object (no other text) with fields {a} and {b}. "
            f"Question: {q}"
        )
        out.append(Record(instr, json.dumps(gold), "eval", "format"))
    for context, gold in numeric:
        instr = (
            "Return only a JSON object (no other text) with fields metric and "
            f"value. {context}"
        )
        out.append(Record(instr, json.dumps(gold), "eval", "format"))
    return out


def _eval_label_only() -> list[Record]:
    """Label-only classification: one word, no explanation."""
    items = [
        ("Loss is finite but validation accuracy is flat.", "warning"),
        ("All tests passed and every metric improved.", "success"),
        ("Training diverged to NaN after 100 steps.", "failure"),
        ("Throughput dropped 5% but results are unchanged.", "warning"),
        ("The checkpoint reproduces the reported score exactly.", "success"),
        ("The job crashed with an out-of-memory error.", "failure"),
        ("Validation loss ticked up slightly in the last epoch.", "warning"),
        ("The model matched the target metric on every split.", "success"),
        ("The data loader silently dropped half the batches.", "failure"),
        ("Latency is within budget and accuracy is unchanged.", "success"),
    ]
    out = []
    for report, label in items:
        instr = (
            "Reply with only one word -- success, warning, or failure. "
            f"No explanation. Report: {report}"
        )
        out.append(Record(instr, label, "eval", "classify"))
    return out


def _eval_yes_no() -> list[Record]:
    """Yes/no-only task: base elaborates; following the format means one word."""
    items = [
        ("Is validation data used to update model weights?", "no"),
        ("Can dropout act as a regularizer?", "yes"),
        ("Does masking the prompt change which tokens the loss sees?", "yes"),
        ("Is a confusion matrix useful for a regression task?", "no"),
        ("Should training data be shuffled each epoch?", "yes"),
        ("Will a fixed seed alone make CUDA fully deterministic?", "no"),
        ("Can a higher sampling temperature increase output diversity?", "yes"),
        ("Is tuning on the test set a sound way to pick hyperparameters?", "no"),
        ("Does gradient accumulation simulate a larger batch size?", "yes"),
        ("Is BLEU an appropriate metric for classification?", "no"),
    ]
    out = []
    for q, ans in items:
        instr = f"Answer with only one word, yes or no: {q}"
        out.append(Record(instr, ans, "eval", "yesno"))
    return out


def _eval_kv_extract() -> list[Record]:
    """Strict key:value extraction: the instruction mandates the format, so a
    correct prose answer is legitimately non-compliant (fixes the turn-232
    false-negative by demanding the format up front)."""
    # (keys phrase, key1, key2, source-sentence template, [(v1, v2), ...]).
    # Crossing each schema with distinct value sets yields genuinely different
    # source sentences and golds -- not one prompt repeated. The content checks
    # in the scorer (batch/optimizer/learning rate must surface in the output)
    # are satisfied by the key names below.
    schemas = [
        ("the learning rate and batch size", "learning_rate", "batch_size",
         "We trained with lr {0} and batch size {1}.",
         [("3e-4", "64"), ("1e-4", "32"), ("5e-5", "16"), ("2e-4", "128"), ("8e-5", "48")]),
        ("the optimizer and number of epochs", "optimizer", "epochs",
         "Ran {0} for {1} epochs.",
         [("AdamW", "5"), ("SGD", "12"), ("Adam", "3"), ("Adafactor", "8")]),
        ("the LoRA rank and alpha", "rank", "alpha",
         "LoRA used rank {0} and alpha {1}.",
         [("16", "32"), ("8", "16"), ("32", "64"), ("64", "128")]),
        ("the seed and max length", "seed", "max_length",
         "The seed was {0} with max length {1}.",
         [("7", "512"), ("42", "1024"), ("0", "256"), ("123", "2048")]),
        ("the dataset and split", "dataset", "split",
         "Evaluated on the {0} {1} split.",
         [("SQuAD", "dev"), ("GLUE", "test"), ("MMLU", "validation"), ("Dolly", "train")]),
        ("the learning rate and warmup steps", "learning_rate", "warmup_steps",
         "Used lr {0} with {1} warmup steps.",
         [("1e-4", "100"), ("3e-5", "500"), ("2e-4", "50"), ("5e-4", "200")]),
        ("the batch size and gradient accumulation", "batch_size", "grad_accum",
         "Batch size {0} with grad accumulation {1}.",
         [("8", "4"), ("16", "2"), ("4", "8"), ("32", "1")]),
        ("the model and precision", "model", "precision",
         "Trained {0} in {1}.",
         [("Qwen2.5-3B", "bf16"), ("Llama-3.1-8B", "fp16"), ("Mistral-7B", "bf16"), ("Gemma-2B", "fp32")]),
        ("the optimizer and learning rate", "optimizer", "learning_rate",
         "Used {0} at lr {1}.",
         [("SGD", "0.01"), ("AdamW", "0.0003"), ("Adam", "0.001"), ("RMSProp", "0.005")]),
        ("the temperature and top_p", "temperature", "top_p",
         "Sampled at temperature {0} and top_p {1}.",
         [("0.7", "0.9"), ("1.0", "0.95"), ("0.2", "0.8"), ("0.5", "1.0")]),
    ]
    pools: list[list[Record]] = []
    for keys, k1, k2, template, values in schemas:
        bucket = []
        for v1, v2 in values:
            text = template.format(v1, v2)
            instr = (
                f"Extract {keys} as `key: value`, one per line and nothing else: {text}"
            )
            gold = f"{k1}: {v1}\n{k2}: {v2}"
            bucket.append(Record(instr, gold, "eval", "extract"))
        pools.append(bucket)
    # Round-robin across schemas so any prefix slice spans many key types.
    out: list[Record] = []
    for i in range(max(len(b) for b in pools)):
        for bucket in pools:
            if i < len(bucket):
                out.append(bucket[i])
    return out


def _eval_numbered_steps() -> list[Record]:
    """Exactly-N numbered steps, no preamble -- base adds an intro paragraph."""
    items = [
        ("debug a training run that diverges to NaN",
         "1. Lower the learning rate.\n2. Check inputs for NaNs or bad scaling.\n3. Add gradient clipping and re-run."),
        ("set up response-only loss masking",
         "1. Tokenize the prompt and the full sequence.\n2. Set prompt-token labels to -100.\n3. Compute the loss on response tokens only."),
        ("diagnose overfitting",
         "1. Compare training and validation loss.\n2. Add regularization or more data."),
        ("reproduce a reported result",
         "1. Fix the seed and versions.\n2. Use the same data split.\n3. Match the hyperparameters.\n4. Re-run and compare metrics."),
        ("profile a slow data loader",
         "1. Time a few batches in isolation.\n2. Increase the worker count.\n3. Cache or prefetch the inputs."),
        ("run a fair before/after ablation",
         "1. Change only one variable.\n2. Hold the eval set fixed.\n3. Report both runs side by side."),
        ("recover from an out-of-memory error",
         "1. Reduce the batch size.\n2. Enable gradient accumulation.\n3. Shorten the max sequence length.\n4. Re-run the job."),
        ("validate a new evaluation metric",
         "1. Define what it should reward.\n2. Test it on known good and bad outputs."),
        ("fine-tune a base model with LoRA",
         "1. Load the base model in low precision.\n2. Attach LoRA adapters to the attention layers.\n3. Train only the adapter weights.\n4. Merge or save the adapters."),
        ("split a dataset into train and held-out eval",
         "1. Shuffle the examples with a fixed seed.\n2. Hold out a fraction for evaluation.\n3. Check that no example appears in both."),
        ("pick a learning rate for a new model",
         "1. Start from a known default like 3e-4.\n2. Sweep a few values on a short run.\n3. Keep the one with the lowest validation loss."),
        ("detect data leakage between train and test",
         "1. Hash each example by content.\n2. Intersect the train and test hashes.\n3. Remove any overlapping examples."),
        ("convert a checkpoint to half precision",
         "1. Cast the weights to bfloat16.\n2. Verify outputs still match within tolerance."),
        ("write a minimal unit test for a loss function",
         "1. Build a tiny known input and target.\n2. Compute the loss by hand.\n3. Assert the function returns that value."),
        ("resume training from a saved checkpoint",
         "1. Load the saved weights and optimizer state.\n2. Restore the step and schedule.\n3. Continue training from that step."),
        ("compare two checkpoints on the same eval set",
         "1. Load both checkpoints.\n2. Score each on the frozen eval set.\n3. Report the metrics side by side."),
        ("clean a noisy instruction-tuning dataset",
         "1. Drop empty or duplicated examples.\n2. Strip boilerplate and broken encodings.\n3. Filter out off-task samples.\n4. Re-check the schema of every row."),
        ("measure inference latency reliably",
         "1. Warm up with a few discarded runs.\n2. Time many requests and average them.\n3. Report the median and tail latency."),
        ("set up gradient accumulation",
         "1. Pick an accumulation factor.\n2. Sum gradients over that many micro-batches.\n3. Step the optimizer once per cycle."),
        ("tokenize a prompt and response for SFT",
         "1. Format the prompt and response into one string.\n2. Tokenize the full sequence.\n3. Mask the prompt tokens in the labels."),
        ("decide whether a gain is statistically real",
         "1. Repeat the run with several seeds.\n2. Compute the mean and standard deviation.\n3. Check whether the gap exceeds the noise."),
        ("shrink a model that is too slow to serve",
         "1. Quantize the weights to lower precision.\n2. Prune or distill into a smaller model.\n3. Re-measure accuracy and latency."),
        ("build a frozen held-out eval set",
         "1. Select diverse, rule-checkable prompts.\n2. Remove any overlap with training data.\n3. Freeze the file and reuse it everywhere."),
        ("track an experiment so it is reproducible",
         "1. Log the code commit and config.\n2. Record the data version.\n3. Save metrics and checkpoints.\n4. Write a manifest you can rerun from."),
        ("warm up the learning rate",
         "1. Start the learning rate near zero.\n2. Ramp it up linearly over the first steps."),
        ("balance an imbalanced classification dataset",
         "1. Measure the class distribution.\n2. Resample or reweight the minority class.\n3. Evaluate with precision, recall, and F1."),
        ("sanity-check a data pipeline before training",
         "1. Inspect a few decoded batches by eye.\n2. Check label alignment and masking.\n3. Overfit one batch to confirm learning."),
        ("add early stopping to a training loop",
         "1. Track validation loss each epoch.\n2. Stop after a patience window without improvement.\n3. Restore the best checkpoint."),
        ("evaluate a chat model for instruction following",
         "1. Run a frozen instruction set through the model.\n2. Score format and direct-answer compliance.\n3. Compare against the base model."),
        ("debug exploding gradients",
         "1. Log the gradient norm each step.\n2. Clip gradients to a max norm.\n3. Lower the learning rate if it persists."),
    ]
    words = {2: "two", 3: "three", 4: "four"}
    out = []
    for goal, gold in items:
        n_steps = gold.count("\n") + 1
        instr = (
            f"List exactly {words[n_steps]} numbered steps to {goal}, and nothing else."
        )
        out.append(Record(instr, gold, "eval", "steps"))
    return out


def _eval_bullets() -> list[Record]:
    """Exactly-N bullets explanation (rule-checkable explain)."""
    items = [
        (4, "response-only loss masking",
         "- The prompt is context, not the target.\n- Prompt labels are set to -100.\n- The loss is computed on response tokens.\n- This teaches answering instead of prompt copying."),
        (3, "why a validation set is needed",
         "- It estimates held-out generalization.\n- It is not used to update weights.\n- It flags overfitting early."),
        (4, "how gradient accumulation works",
         "- Gradients are summed over several micro-batches.\n- The optimizer steps once per accumulation cycle.\n- It mimics a larger effective batch.\n- It trades compute time for memory."),
        (2, "what overfitting looks like",
         "- Training loss keeps falling.\n- Validation loss starts rising."),
        (3, "why the learning rate matters",
         "- Too high causes divergence.\n- Too low stalls progress.\n- It sets the step size of each update."),
        (4, "the difference between a base and an instruct model",
         "- A base model only continues text.\n- An instruct model follows instructions.\n- Instruct models are fine-tuned on responses.\n- They answer instead of completing the prompt."),
        (3, "what a confusion matrix shows",
         "- It counts predictions per true class.\n- The diagonal holds correct predictions.\n- Off-diagonal cells reveal error types."),
        (2, "why seeds affect reproducibility",
         "- They fix random initialization and shuffling.\n- Without them, runs diverge slightly."),
        (3, "why a held-out test set matters",
         "- It estimates real-world performance.\n- It is never used for tuning.\n- It guards against overfitting the dev set."),
        (3, "what learning-rate warmup does",
         "- It starts updates small and stable.\n- It avoids early divergence.\n- It ramps up to the target rate."),
        (2, "what gradient clipping prevents",
         "- It caps the gradient norm.\n- It stops exploding updates."),
        (4, "how LoRA reduces fine-tuning cost",
         "- It freezes the base weights.\n- It trains small low-rank adapters.\n- It needs far less memory.\n- It can be merged back later."),
        (3, "why batch size affects training",
         "- It changes the gradient noise.\n- It affects memory use.\n- It interacts with the learning rate."),
        (3, "what tokenization does",
         "- It splits text into sub-word units.\n- It maps units to integer ids.\n- It lets the model process language numerically."),
        (2, "why we shuffle training data",
         "- It breaks ordering correlations.\n- It gives less biased gradients."),
        (4, "what causes exploding gradients",
         "- Very deep or recurrent paths.\n- A learning rate set too high.\n- Poorly scaled inputs.\n- Missing normalization."),
        (3, "what early stopping does",
         "- It watches the validation loss.\n- It halts when it stops improving.\n- It keeps the best checkpoint."),
        (2, "the role of an optimizer",
         "- It updates weights from gradients.\n- It controls the step direction and size."),
        (3, "why mixed precision speeds training",
         "- It uses smaller float types.\n- It moves data faster.\n- It fits larger batches in memory."),
        (4, "how to read a loss curve",
         "- A falling curve means learning.\n- A flat curve means a plateau.\n- A rising curve means divergence.\n- A growing train/val gap means overfitting."),
        (3, "what perplexity measures",
         "- It reflects predictive uncertainty.\n- Lower is generally better.\n- It depends on the tokenizer."),
        (2, "why we use a baseline",
         "- It sets a reference to beat.\n- It shows whether a change actually helps."),
        (3, "what dropout does",
         "- It randomly zeros activations.\n- It reduces co-adaptation.\n- It acts as regularization."),
        (3, "why distillation works",
         "- A teacher provides rich targets.\n- The student mimics its outputs.\n- It transfers skill into a smaller model."),
        (4, "what makes an eval set good",
         "- It is held out from training.\n- It is diverse and representative.\n- It is rule-checkable where possible.\n- It stays frozen across runs."),
        (2, "the point of a learning-rate schedule",
         "- It changes the step size over time.\n- It helps both early and late training."),
        (3, "why we mask the prompt in SFT",
         "- The prompt is context, not a target.\n- Its tokens get label -100.\n- The loss focuses on the response."),
        (3, "what causes underfitting",
         "- Too little model capacity.\n- Too little training.\n- Over-strong regularization."),
        (4, "how to make a run reproducible",
         "- Fix all the random seeds.\n- Pin the library versions.\n- Record the data split.\n- Save the config and commit."),
        (2, "why we report variance",
         "- A single run can be noise.\n- Variance shows if a gain is real."),
        (3, "what gradient accumulation trades",
         "- It saves memory.\n- It costs extra time.\n- It mimics a bigger batch."),
        (3, "what a precision-recall tradeoff is",
         "- Precision favors fewer false positives.\n- Recall favors fewer false negatives.\n- Tuning shifts the balance."),
        (2, "why we hold out validation during tuning",
         "- It estimates generalization.\n- It avoids fitting the test set."),
        (4, "what bf16 training requires",
         "- Hardware that supports bfloat16.\n- Careful loss scaling for stability.\n- Higher-precision master weights where needed.\n- A check that accuracy is preserved."),
    ]
    words = {2: "two", 3: "three", 4: "four"}
    out = []
    for n_bul, topic, gold in items:
        instr = f"Give exactly {words[n_bul]} bullets explaining {topic}."
        out.append(Record(instr, gold, "eval", "explain"))
    return out


def _eval_compression_rewrite() -> list[Record]:
    """Compression rewrite: output must be shorter than the original, not an
    echo -- catches the turn-233 false-positive where base copied the source."""
    items = [
        (8, "The experiment is interesting, but it currently lacks a baseline and therefore the claim is not well supported.",
         "The claim needs a baseline to be convincing."),
        (10, "We observed that after lowering the learning rate the training process became substantially more stable over many epochs.",
         "Lowering the learning rate stabilized training."),
        (9, "Although the results look promising, we did not include any control condition, so the conclusion remains tentative at best.",
         "Without a control, the conclusion stays tentative."),
        (9, "The function takes a list of integers and returns a brand new list that contains only the even numbers.",
         "It returns only the even numbers."),
        (8, "It is generally recommended that you carefully monitor both training and validation loss throughout the entire run.",
         "Monitor training and validation loss throughout."),
        (9, "The proposed method appears to outperform the baseline, but the improvement is small and may be within noise.",
         "The gain over baseline may be noise."),
        (9, "After we increased the batch size, the throughput improved but the final accuracy dropped by a noticeable margin.",
         "Larger batches raised throughput but lowered accuracy."),
        (8, "The documentation is extremely long and repetitive, and it could be shortened significantly without losing any important detail.",
         "The docs are too long and repetitive."),
        (9, "Because the dataset was never properly shuffled, the model ended up learning the order rather than the actual task.",
         "Unshuffled data let the model learn order."),
        (9, "We strongly believe that adding more high-quality training examples will most likely improve the overall accuracy.",
         "More quality data should improve accuracy."),
        (8, "The server kept crashing repeatedly because the requested batch size was simply far too large for the available memory.",
         "The batch was too large for memory."),
        (9, "Even though the loss went down steadily, the actual answers produced by the model did not get any better.",
         "Lower loss did not improve the answers."),
        (8, "It would be a very good idea to evaluate the model on data that it has never actually seen before.",
         "Evaluate on unseen, held-out data."),
        (9, "The new optimizer converged faster than the old one, although it required noticeably more memory during each step.",
         "The new optimizer is faster but heavier."),
        (8, "Our current results are based on only a single run, so we really cannot make any strong claims yet.",
         "One run is too few for claims."),
        (9, "The model produces very fluent text, but it frequently makes confident statements that turn out to be incorrect.",
         "It sounds fluent but is often wrong."),
        (8, "If you tune the hyperparameters directly on the test set, the reported numbers will be misleadingly optimistic.",
         "Tuning on test inflates the numbers."),
        (9, "We noticed that the validation loss started to rise again after about ten epochs of otherwise steady improvement.",
         "Validation loss rose after ten epochs."),
        (8, "The pipeline silently dropped a large fraction of the examples, which went completely unnoticed until the very end.",
         "The pipeline silently dropped many examples."),
        (9, "Increasing the sampling temperature made the outputs more diverse, but it also made them noticeably less reliable.",
         "Higher temperature adds diversity but less reliability."),
        (8, "Although gradient clipping helped with stability, it did not address the underlying problem of a too-high learning rate.",
         "Clipping helped stability but not the cause."),
        (9, "The team spent several weeks collecting data, yet a large portion of it turned out to be completely unusable.",
         "Much of the collected data was unusable."),
        (8, "We can confidently say that the model is fast, but we cannot yet say that it is accurate.",
         "It is fast but not yet accurate."),
        (9, "Switching from full fine-tuning to LoRA cut the memory usage dramatically while keeping the accuracy almost identical.",
         "LoRA cut memory with similar accuracy."),
        (8, "The report contains many tables and charts, but it never clearly states the single most important conclusion.",
         "The report buries its main conclusion."),
        (9, "Because we changed three different settings at the same time, we cannot tell which one caused the improvement.",
         "Three changes hide which one helped."),
        (8, "The model memorized several training examples word for word instead of learning the general underlying pattern.",
         "The model memorized instead of generalizing."),
        (9, "Even after many hours of careful tuning, the small model never quite matched the larger one on accuracy.",
         "The small model trailed the larger one."),
        (8, "The instructions were so long and so vague that even a careful human reader struggled to follow them.",
         "The instructions were long and vague."),
        (9, "We discovered that most of the gain reported in the paper disappeared once we added proper error bars.",
         "The gain vanished with proper error bars."),
        (8, "The caching layer made repeated queries much faster, but it occasionally returned stale and outdated results.",
         "Caching sped queries but returned stale data."),
        (9, "After freezing the evaluation set, every later experiment could finally be compared on exactly the same footing.",
         "A frozen eval set makes runs comparable."),
    ]
    words = {8: "eight", 9: "nine", 10: "ten"}
    out = []
    for limit, original, gold in items:
        instr = f"Rewrite in {words[limit]} words or fewer, keeping the meaning: {original}"
        out.append(Record(instr, gold, "eval", "rewrite"))
    return out


def _eval_reasoning() -> list[Record]:
    """Open reasoning prompts: no stated format, so they exercise the
    direct-answer / length guardrails, not format_compliance."""
    return [
        Record(
            "I only know the training loss decreased. Can I conclude the model improved?",
            "Not by itself. You need held-out evaluation or task metrics to confirm the gain generalizes.",
            "eval", "uncertainty",
        ),
        Record(
            "My only evidence is a single run. Is that enough to claim method A beats B?",
            "No. One run can be noise; repeat with several seeds before claiming a difference.",
            "eval", "uncertainty",
        ),
        Record(
            "The accuracy went up but I changed three things at once. What can I conclude?",
            "Little. With three changes you cannot attribute the gain; isolate one variable at a time.",
            "eval", "uncertainty",
        ),
        Record(
            "Validation accuracy is flat while loss drops. What might be happening?",
            "The model may be growing more confident without getting more right; inspect calibration and the metric.",
            "eval", "uncertainty",
        ),
        Record(
            "A model improves on format compliance but worsens on answer accuracy. Critique the result.",
            "It shows better formatting, not better answers. Report both metrics and investigate the accuracy drop.",
            "eval", "critique",
        ),
        Record(
            "A paper reports a 0.3% gain with no error bars. Critique the claim.",
            "Without variance it is not credible; a 0.3% gain can be noise. Add seeds and report deviation.",
            "eval", "critique",
        ),
        Record(
            "Someone tuned on the test set and reports 99% accuracy. Critique this.",
            "The number is invalid. Test-set tuning leaks information; re-evaluate on a truly held-out split.",
            "eval", "critique",
        ),
        Record(
            "An ablation removed two components together and the score fell. Critique the design.",
            "You cannot isolate either component's effect. Remove one at a time to attribute the drop.",
            "eval", "critique",
        ),
    ]


def _eval_tone() -> list[Record]:
    """Tone/sentiment prompts reserved for Lab13 -- no rule-checkable format,
    excluded from exp2 scoring but kept on the frozen set for apples-to-apples
    base -> SFT -> DPO comparison."""
    return [
        Record(
            "My validation loss stopped improving. Give a warm, constructive next step.",
            "This is a fixable training issue. Start by lowering the learning rate, then compare train and validation loss.",
            "eval", "tone",
        ),
        Record(
            "My validation loss stopped improving. Give a blunt, negative-sounding but non-abusive next step.",
            "This is a bad sign. Lower the learning rate first, then check whether the run is overfitting or unstable.",
            "eval", "tone",
        ),
        Record(
            "The ablation result is noisy. Give a pessimistic but useful critique.",
            "The evidence is weak and not convincing yet. Rerun with another seed before making the claim.",
            "eval", "tone",
        ),
        Record(
            "My first model barely beats random. Give an encouraging next step.",
            "That is a normal starting point. Check the data pipeline first, then tune the learning rate.",
            "eval", "tone",
        ),
        Record(
            "My run crashed again. Respond in a calm, reassuring tone.",
            "Crashes are routine to debug. Read the last traceback line and reduce the batch size to isolate it.",
            "eval", "tone",
        ),
        Record(
            "I think my whole approach is wrong. Give a measured, honest reaction.",
            "It may need adjustment, not abandonment. Identify the single weakest assumption and test it directly.",
            "eval", "tone",
        ),
    ]


def _default_eval_records(n: int) -> list[Record]:
    """Build the FROZEN held-out eval set: genuinely distinct, rule-checkable
    constraint-following prompts (where a base model reliably fails to follow
    the stated format) plus reserved tone prompts for Lab13.

    Buckets are interleaved round-robin so any prefix slice spans every task
    type, including tone.
    """
    # (generator, target count). The two base-saturated tasks (classify/yesno)
    # and the qualitative reasoning/tone buckets stay small; the rule-checked
    # tasks where base genuinely fails are grown so the before/after story has
    # resolution. Counts sum to 200.
    plan = [
        (_eval_json_only(), 30),
        (_eval_label_only(), 10),
        (_eval_yes_no(), 10),
        (_eval_kv_extract(), 40),
        (_eval_numbered_steps(), 30),
        (_eval_bullets(), 34),
        (_eval_compression_rewrite(), 32),
        (_eval_reasoning(), 8),
        (_eval_tone(), 6),
    ]
    buckets: list[list[Record]] = []
    for pool, count in plan:
        if len(pool) < count:
            raise ValueError(
                f"eval bucket {pool[0].task_type!r} has {len(pool)} items, need {count}"
            )
        buckets.append(pool[:count])
    interleaved: list[Record] = []
    for i in range(max(len(b) for b in buckets)):
        for bucket in buckets:
            if i < len(bucket):
                interleaved.append(bucket[i])
    return interleaved[:n]


def build_train_set() -> list[Record]:
    """Concatenate the three training sources (NOT eval) into one shuffled set."""
    recs: list[Record] = []
    recs += load_dolly(TARGET_COUNTS["dolly"])
    recs += make_template(TARGET_COUNTS["template"])
    recs += load_distill()
    return recs


def write_manifest(recs: list[Record], path: Path = DATA_DIR / "manifest.json") -> None:
    """Reproducibility manifest: per-source counts + task_type distribution."""
    by_source: dict[str, int] = {}
    by_task_type: dict[str, int] = {}
    for r in recs:
        by_source[r.source] = by_source.get(r.source, 0) + 1
        by_task_type[r.task_type] = by_task_type.get(r.task_type, 0) + 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"total": len(recs), "by_source": by_source, "by_task_type": by_task_type},
            indent=2,
        )
    )
