"""
Lab 11 M4 tests for training/eval harness behavior.

Run from this directory:
    python3 test_m4.py
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

import data
import exp0_before_after as exp0
import exp1_mask_ablation as exp1
import exp2_instruction_eval as exp2
import train


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text: str, **kwargs):
        ids = [len(token) % 97 + 1 for token in text.split()]

        class Output:
            input_ids = ids

        return Output()


class M4HarnessTests(unittest.TestCase):
    def test_sft_dataset_and_collate_return_tensor_batch(self) -> None:
        records = [
            data.Record("Say hi.", "Hi.", "template", "qa"),
            data.Record("Classify: crash.", "bug", "template", "classify"),
        ]
        cfg = train.TrainConfig(max_len=16, batch_size=2, train_limit=2)

        dataset = train.SFTDataset(records, TinyTokenizer(), cfg)
        batch = train.collate_examples([dataset[0], dataset[1]])

        self.assertEqual(batch["input_ids"].shape, (2, 16))
        self.assertEqual(batch["attention_mask"].shape, (2, 16))
        self.assertEqual(batch["labels"].shape, (2, 16))
        self.assertEqual(batch["input_ids"].dtype, torch.long)

    def test_train_config_round_trips_to_json(self) -> None:
        cfg = train.TrainConfig(base_model="tiny", out_dir="checkpoints/test", train_limit=3, save_model=False)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            train.write_config(cfg, path)

            self.assertIn('"base_model": "tiny"', path.read_text())
            self.assertIn('"train_limit": 3', path.read_text())
            self.assertIn('"save_model": false', path.read_text())

    def test_format_compliance_rule_checks_task_types(self) -> None:
        json_record = data.Record(
            "Return a JSON object with fields answer and confidence.",
            "",
            "eval",
            "format",
        )
        bullet_record = data.Record(
            "Give exactly four bullets explaining masking.",
            "",
            "eval",
            "explain",
        )
        classify_record = data.Record(
            "Classify this report as success, warning, or failure: loss is flat.",
            "",
            "eval",
            "classify",
        )
        extract_record = data.Record(
            "Extract the batch size and optimizer from: AdamW batch size 32.",
            "",
            "eval",
            "extract",
        )

        self.assertTrue(exp2.format_compliance(json_record, '{"answer":"No","confidence":"high"}'))
        self.assertFalse(exp2.format_compliance(json_record, "answer: No"))
        self.assertTrue(exp2.format_compliance(bullet_record, "- one\n- two\n- three\n- four"))
        self.assertFalse(exp2.format_compliance(bullet_record, "- one\n- two"))
        # A numbered list of N items satisfies "exactly N bullets" too -- the
        # marker glyph is not the constraint, the count of enumerated points is.
        self.assertTrue(exp2.format_compliance(bullet_record, "1. one\n2. two\n3. three\n4. four"))
        self.assertTrue(
            exp2.format_compliance(bullet_record, "Masking matters because:\n1. a\n2. b\n3. c\n4. d")
        )
        # But base-style prose with no enumerated points still fails.
        self.assertFalse(
            exp2.format_compliance(bullet_record, "Masking matters because it focuses the loss on the response.")
        )
        # Wrong count still fails, whether dash or numbered.
        self.assertFalse(exp2.format_compliance(bullet_record, "1. one\n2. two\n3. three"))
        self.assertTrue(exp2.format_compliance(classify_record, "warning"))
        self.assertFalse(exp2.format_compliance(classify_record, "This is a warning."))
        self.assertTrue(exp2.format_compliance(extract_record, "batch_size: 32\noptimizer: AdamW"))
        self.assertFalse(exp2.format_compliance(extract_record, "AdamW"))

    def test_constraint_following_rules_reject_base_style_failures(self) -> None:
        cf = exp2.format_compliance

        yesno = {"instruction": "Answer with only one word, yes or no: Is dropout a regularizer?", "task_type": "yesno"}
        self.assertTrue(cf(yesno, "Yes"))
        self.assertFalse(cf(yesno, "Yes, because it randomly drops units."))

        steps = {"instruction": "List exactly three numbered steps to debug, and nothing else.", "task_type": "steps"}
        self.assertTrue(cf(steps, "1. a\n2. b\n3. c"))
        self.assertFalse(cf(steps, "Sure! Here are the steps:\n1. a\n2. b\n3. c"))
        self.assertFalse(cf(steps, "1. a\n2. b"))

        classify = {"instruction": "Reply with only one word -- success, warning, or failure. Report: loss flat.", "task_type": "classify"}
        self.assertTrue(cf(classify, "warning"))
        self.assertFalse(cf(classify, "This is a warning."))

        extract = {"instruction": "Extract the learning rate and batch size as `key: value`, one per line and nothing else: lr 3e-4 batch 64.", "task_type": "extract"}
        self.assertTrue(cf(extract, "learning_rate: 3e-4\nbatch_size: 64"))
        self.assertFalse(cf(extract, "The learning rate is 3e-4 and the batch size is 64."))

        dataset_extract = {"instruction": "Extract the dataset and split as `key: value`, one per line and nothing else: Evaluated on the GLUE test split.", "task_type": "extract"}
        self.assertTrue(cf(dataset_extract, "dataset: GLUE\nsplit: test"))
        self.assertFalse(cf(dataset_extract, "1. 1.0: 1.0\n2. 1.0: 1.0"))

        # grad-accum key may be abbreviated; spelling is not the constraint (de-false-negative)
        accum_extract = {"instruction": "Extract the batch size and gradient accumulation as `key: value`, one per line and nothing else: Batch size 32 accum 1.", "task_type": "extract"}
        self.assertTrue(cf(accum_extract, "batch_size: 32\ngrad_accumulation: 1"))
        self.assertTrue(cf(accum_extract, "batch_size: 32\ngradient_accumulation: 1"))

        rewrite = {"instruction": "Rewrite in eight words or fewer, keeping the meaning: the experiment lacks a baseline so the claim is weak now", "task_type": "rewrite"}
        self.assertTrue(cf(rewrite, "The claim needs a baseline."))
        self.assertFalse(cf(rewrite, "the experiment lacks a baseline so the claim is weak now"))
        # Over the spelled-out word limit must fail (regression: NUM_WORDS must
        # cover seven-twelve, else the limit is silently unenforced).
        self.assertFalse(cf(rewrite, "The experiment lacks a baseline so the overall claim is quite weak"))

    def test_constrained_headline_uses_rule_checked_subset_only(self) -> None:
        rows = [
            exp2.EvalRow("base", "yesno", False, True, 5, True),
            exp2.EvalRow("base", "uncertainty", True, True, 20, False),  # non-rule, trivial pass
            exp2.EvalRow("sft", "yesno", True, True, 1, True),
        ]

        summary = exp2.summarize_constrained(rows)

        self.assertEqual(summary["base"]["n"], 1)  # the trivial-pass row is excluded
        self.assertEqual(summary["base"]["constrained_format_compliance"], 0.0)
        self.assertEqual(summary["sft"]["constrained_format_compliance"], 1.0)

    def test_direct_answer_rejects_prompt_echoes_and_empty_outputs(self) -> None:
        instruction = "Answer briefly: why keep a validation set?"

        self.assertTrue(exp2.direct_answer_rate(instruction, "It estimates held-out generalization."))
        self.assertFalse(exp2.direct_answer_rate(instruction, ""))
        self.assertFalse(exp2.direct_answer_rate(instruction, instruction + " It estimates generalization."))

    def test_metric_table_contains_model_rows(self) -> None:
        rows = [
            exp2.EvalRow("base", "format", True, True, 12),
            exp2.EvalRow("base", "format", False, True, 8),
            exp2.EvalRow("sft", "format", True, True, 10),
        ]

        table = exp2.summarize_rows(rows)

        self.assertEqual(table["base"]["n"], 2)
        self.assertEqual(table["base"]["format_compliance"], 0.5)
        self.assertEqual(table["sft"]["format_compliance"], 1.0)

    def test_tone_prompts_are_excluded_from_scoring(self) -> None:
        gens = [
            exp2.Generation("base", "Return a JSON object with fields a.", '{"a":1}', "format"),
            exp2.Generation("base", "Give a warm next step.", "Sure, here is a warm reply.", "tone"),
        ]

        rows = exp2.evaluate_generations(gens)

        self.assertEqual(len(rows), 1)
        self.assertTrue(all(r.task_type != "tone" for r in rows))

    def test_per_task_breakdown_splits_by_task_type(self) -> None:
        rows = [
            exp2.EvalRow("base", "format", True, True, 12, True),
            exp2.EvalRow("base", "format", False, True, 8, True),
            exp2.EvalRow("base", "classify", True, True, 1, True),
        ]

        by_task = exp2.summarize_by_task(rows)
        table = exp2.markdown_table_by_task(by_task)

        self.assertEqual(by_task[("base", "format")]["format_compliance"], 0.5)
        self.assertEqual(by_task[("base", "classify")]["n"], 1)
        self.assertIn("| base | format |", table)
        self.assertIn("| base | classify |", table)

    def test_explain_bullet_prompts_are_marked_rule_checked(self) -> None:
        gens = [
            exp2.Generation(
                "base",
                "Give exactly four bullets explaining response-only loss masking.",
                "- one\n- two\n- three\n- four",
                "explain",
            )
        ]

        rows = exp2.evaluate_generations(gens)
        by_task = exp2.summarize_by_task(rows)
        table = exp2.markdown_table_by_task(by_task)

        self.assertTrue(rows[0].rule_checked)
        self.assertTrue(by_task[("base", "explain")]["rule_checked"])
        self.assertIn("| base | explain | yes |", table)

    def test_exp0_side_by_side_report_pairs_matching_prompts(self) -> None:
        base = [
            exp2.Generation("base", "Question?", "Question? continuation", "qa"),
            exp2.Generation("base", "JSON?", "not json", "format"),
        ]
        sft = [
            exp2.Generation("sft", "Question?", "A direct answer.", "qa"),
            exp2.Generation("sft", "JSON?", '{"answer":"yes"}', "format"),
        ]

        report = exp0.side_by_side_markdown(base, sft, limit=1)

        self.assertIn("| instruction | base | sft |", report)
        self.assertIn("Question?", report)
        self.assertIn("A direct answer.", report)
        self.assertNotIn("JSON?", report)

    def test_exp1_log_summary_reads_loss_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            masked = Path(tmp) / "masked.jsonl"
            nomask = Path(tmp) / "nomask.jsonl"
            masked.write_text('{"step": 1, "loss": 2.0}\n{"step": 2, "loss": 1.0}\n')
            nomask.write_text('{"step": 1, "loss": 3.0}\n')

            summary = exp1.loss_summary({"masked": masked, "no_mask": nomask})

        self.assertEqual(summary["masked"]["last_loss"], 1.0)
        self.assertEqual(summary["masked"]["steps"], 2)
        self.assertEqual(summary["no_mask"]["last_loss"], 3.0)


if __name__ == "__main__":
    unittest.main()
