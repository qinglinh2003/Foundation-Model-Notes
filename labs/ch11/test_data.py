"""
Lab 11 data-pipeline tests.

Run from this directory:
    python3 test_data.py
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import data


class DataPipelineTests(unittest.TestCase):
    def test_template_records_have_stable_schema_and_sources(self) -> None:
        records = data.make_template(12)

        self.assertEqual(len(records), 12)
        self.assertTrue({r.source for r in records} == {"template"})
        self.assertTrue({r.task_type for r in records} >= {"format", "classify", "extract", "rewrite"})
        for record in records:
            self.assertTrue(record.instruction.strip())
            self.assertTrue(record.response.strip())

    def test_template_records_are_unique_at_target_count(self) -> None:
        records = data.make_template(data.TARGET_COUNTS["template"])

        self.assertEqual(len(records), data.TARGET_COUNTS["template"])
        self.assertEqual(
            len({(r.instruction, r.response) for r in records}),
            data.TARGET_COUNTS["template"],
        )

    def test_template_uniqueness_is_genuine_not_a_counter_suffix(self) -> None:
        """Uniqueness must come from real content variation, not a 'variant N' tail."""
        records = data.make_template(data.TARGET_COUNTS["template"])

        # No row may rely on a synthetic disambiguation suffix.
        for r in records:
            self.assertNotIn("scenario variant", r.instruction.lower())
            self.assertNotIn("variant ", r.instruction.lower())

        # Instructions must be distinct without stripping any trailing counter.
        self.assertEqual(
            len({r.instruction for r in records}),
            len(records),
        )

        # Responses should be genuinely diverse, not a handful of repeated strings.
        unique_responses = len({r.response for r in records})
        self.assertGreaterEqual(unique_responses, 150)

        # Diversity should span every template task type.
        self.assertEqual(
            {r.task_type for r in records},
            {"format", "classify", "extract", "rewrite", "qa"},
        )

    def test_load_distill_reads_jsonl_and_validates_required_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "distill.jsonl"
            path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "instruction": "Summarize this result.",
                                "response": "The result is promising but needs a control.",
                                "source": "distill",
                                "task_type": "critique",
                            }
                        ),
                        "",
                    ]
                )
            )

            records = data.load_distill(path)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].source, "distill")
        self.assertEqual(records[0].task_type, "critique")

    def test_load_eval_can_create_frozen_eval_with_tone_prompts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval_frozen.jsonl"

            records = data.load_eval(path, n=30)

            self.assertEqual(len(records), 30)
            self.assertTrue(path.exists())
            self.assertTrue({r.source for r in records} == {"eval"})
            self.assertIn("tone", {r.task_type for r in records})

    def test_eval_set_is_diverse_and_rule_checkable(self) -> None:
        recs = data._default_eval_records(data.TARGET_COUNTS["eval"])

        # Genuinely distinct prompts -- not one prompt repeated per task type.
        self.assertEqual(len({r.instruction for r in recs}), len(recs))
        self.assertGreaterEqual(len(recs), 60)

        task_types = {r.task_type for r in recs}
        self.assertTrue(
            {"yesno", "steps", "classify", "extract", "rewrite", "format", "explain"}
            <= task_types
        )
        self.assertIn("tone", task_types)

    def test_eval_set_is_200_with_saturated_tasks_held(self) -> None:
        from collections import Counter

        recs = data._default_eval_records(data.TARGET_COUNTS["eval"])
        counts = Counter(r.task_type for r in recs)

        self.assertEqual(len(recs), 200)
        # Base-saturated tasks stay at their original size; headroom tasks grow.
        self.assertEqual(counts["classify"], 10)
        self.assertEqual(counts["yesno"], 10)
        self.assertGreaterEqual(counts["extract"], 30)
        self.assertGreaterEqual(counts["explain"], 30)
        self.assertGreaterEqual(counts["rewrite"], 30)

    def test_every_eval_gold_passes_its_own_scorer(self) -> None:
        # Guards against gold/scorer drift: a reference answer that the scorer
        # would reject means the prompt or rule is inconsistent.
        import exp2_instruction_eval as ex

        recs = data._default_eval_records(data.TARGET_COUNTS["eval"])
        for r in recs:
            if r.task_type in ex.EXCLUDED_TASK_TYPES:
                continue
            spec = {"instruction": r.instruction, "task_type": r.task_type}
            self.assertTrue(
                ex.format_compliance(spec, r.response),
                msg=f"gold rejected by scorer: {r.task_type} :: {r.instruction[:60]}",
            )

    def test_make_distill_prompts_are_response_free_and_diverse(self) -> None:
        self.assertTrue(hasattr(data, "make_distill_prompts"))
        prompts = data.make_distill_prompts(data.TARGET_COUNTS["distill"])

        self.assertEqual(len(prompts), data.TARGET_COUNTS["distill"])
        self.assertEqual(len({p["instruction"] for p in prompts}), data.TARGET_COUNTS["distill"])
        self.assertTrue({p["task_type"] for p in prompts} >= {"format", "classify", "extract", "rewrite", "qa"})
        for prompt in prompts:
            self.assertEqual(set(prompt), {"instruction", "task_type"})
            self.assertIn(prompt["task_type"], data.VALID_TASK_TYPES)
            self.assertTrue(prompt["instruction"].strip())

    def test_manifest_counts_source_and_task_type(self) -> None:
        records = [
            data.Record("a", "b", "template", "format"),
            data.Record("c", "d", "template", "classify"),
            data.Record("e", "f", "distill", "format"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            data.write_manifest(records, path)
            manifest = json.loads(path.read_text())

        self.assertEqual(manifest["total"], 3)
        self.assertEqual(manifest["by_source"], {"template": 2, "distill": 1})
        self.assertEqual(manifest["by_task_type"], {"format": 2, "classify": 1})


if __name__ == "__main__":
    unittest.main()
