"""
Lab 11 distillation-helper tests.

Run from this directory:
    python3 test_distill.py
"""

from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path

import distill


class DistillPromptTests(unittest.TestCase):
    def test_teacher_prompt_enforces_short_de_fluffed_answer(self) -> None:
        prompt = distill.build_teacher_prompt("Explain response-only masking.")

        self.assertIn("1-3 sentences", prompt)
        self.assertIn("Do not restate the instruction", prompt)
        self.assertIn("under 2 short sentences", prompt)
        self.assertIn("Do not include greetings", prompt)
        self.assertIn("Return only the answer", prompt)
        self.assertIn("Explain response-only masking.", prompt)

    def test_teacher_prompt_is_wrapped_with_chat_template(self) -> None:
        class FakeTokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                self.messages = messages
                self.tokenize = tokenize
                self.add_generation_prompt = add_generation_prompt
                return "<chat>rendered</chat>"

        tokenizer = FakeTokenizer()

        self.assertTrue(hasattr(distill, "build_teacher_chat_prompt"))
        rendered = distill.build_teacher_chat_prompt(tokenizer, "Explain response-only masking.")

        self.assertEqual(rendered, "<chat>rendered</chat>")
        self.assertFalse(tokenizer.tokenize)
        self.assertTrue(tokenizer.add_generation_prompt)
        self.assertEqual(tokenizer.messages[0]["role"], "user")
        self.assertIn("Return only the answer", tokenizer.messages[0]["content"])
        self.assertIn("Explain response-only masking.", tokenizer.messages[0]["content"])

    def test_chat_prompt_tokenization_does_not_add_special_tokens_twice(self) -> None:
        class FakeTokenizer:
            def __call__(self, prompt, return_tensors, add_special_tokens):
                self.prompt = prompt
                self.return_tensors = return_tensors
                self.add_special_tokens = add_special_tokens
                return {"input_ids": [[1, 2, 3]]}

        tokenizer = FakeTokenizer()

        encoded = distill.tokenize_teacher_chat_prompt(tokenizer, "<|begin_of_text|><chat>")

        self.assertEqual(encoded, {"input_ids": [[1, 2, 3]]})
        self.assertEqual(tokenizer.prompt, "<|begin_of_text|><chat>")
        self.assertEqual(tokenizer.return_tensors, "pt")
        self.assertFalse(tokenizer.add_special_tokens)

    def test_clean_generation_removes_known_chat_wrappers(self) -> None:
        text = "I'd be happy to help! Response-only masking means train on answers."

        cleaned = distill.clean_generation(text)

        self.assertEqual(cleaned, "Response-only masking means train on answers.")

    def test_load_prompt_records_only_requires_instruction_and_task_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.jsonl"
            path.write_text(json.dumps({"instruction": "Explain masking.", "task_type": "explain"}))

            records = distill.load_prompt_records(path)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].instruction, "Explain masking.")
        self.assertEqual(records[0].response, "")
        self.assertEqual(records[0].source, "distill")


if __name__ == "__main__":
    unittest.main()
