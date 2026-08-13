"""
Lab 11 model objective tests.

Run from this directory:
    python3 test_model.py
"""

from __future__ import annotations

import unittest

import torch

import model


class TinyTokenizer:
    pad_token_id = 0

    def __call__(self, text: str, **kwargs):
        ids = [len(token) + 1 for token in text.split()]

        class Output:
            input_ids = ids

        return Output()


class TinyLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 8):
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, input_ids, attention_mask=None):
        batch, seq = input_ids.shape
        logits = torch.zeros(batch, seq, self.vocab_size, dtype=torch.float32)
        for pos in range(seq - 1):
            target = input_ids[:, pos + 1]
            logits[:, pos, :] = -5.0
            logits[torch.arange(batch), pos, target] = 5.0
        return type("Output", (), {"logits": logits})()


class ModelObjectiveTests(unittest.TestCase):
    def test_format_example_returns_prompt_and_full_text(self) -> None:
        ex = model.SFTExample("Say hi.", "Hi.")

        prompt, full = model.format_example(ex)

        self.assertEqual(prompt, "### Instruction:\nSay hi.\n\n### Response:\n")
        self.assertEqual(full, "### Instruction:\nSay hi.\n\n### Response:\nHi.\n")

    def test_build_labels_masks_prompt_and_padding_only(self) -> None:
        tok = TinyTokenizer()
        ex = model.SFTExample("Say hi.", "Hi there.")

        batch = model.build_labels(tok, ex, max_len=12, mask_prompt=True)
        prompt_len = len(tok(model.format_example(ex)[0]).input_ids)
        full_len = len(tok(model.format_example(ex)[1]).input_ids)

        self.assertEqual(set(batch), {"input_ids", "attention_mask", "labels"})
        self.assertEqual(len(batch["input_ids"]), 12)
        self.assertEqual(len(batch["attention_mask"]), 12)
        self.assertEqual(len(batch["labels"]), 12)
        self.assertEqual(batch["labels"][:prompt_len], [model.IGNORE_INDEX] * prompt_len)
        self.assertTrue(all(label != model.IGNORE_INDEX for label in batch["labels"][prompt_len:full_len]))
        self.assertEqual(batch["labels"][full_len:], [model.IGNORE_INDEX] * (12 - full_len))
        self.assertEqual(batch["attention_mask"][:full_len], [1] * full_len)
        self.assertEqual(batch["attention_mask"][full_len:], [0] * (12 - full_len))

    def test_build_labels_no_mask_ablation_keeps_non_padding_labels(self) -> None:
        tok = TinyTokenizer()
        ex = model.SFTExample("Say hi.", "Hi there.")

        batch = model.build_labels(tok, ex, max_len=12, mask_prompt=False)
        full_len = len(tok(model.format_example(ex)[1]).input_ids)

        self.assertEqual(batch["labels"][:full_len], batch["input_ids"][:full_len])
        self.assertEqual(batch["labels"][full_len:], [model.IGNORE_INDEX] * (12 - full_len))

    def test_build_labels_appends_trained_eos_when_tokenizer_has_one(self) -> None:
        class EosTokenizer(TinyTokenizer):
            eos_token_id = 7

        tok = EosTokenizer()
        ex = model.SFTExample("Say hi.", "Hi there.")
        no_eos_full = len(TinyTokenizer()(model.format_example(ex)[1]).input_ids)

        batch = model.build_labels(tok, ex, max_len=12, mask_prompt=True)

        # EOS is the last non-padding token and it is trained (label != -100).
        self.assertEqual(batch["input_ids"][no_eos_full], 7)
        self.assertEqual(batch["labels"][no_eos_full], 7)
        self.assertEqual(batch["attention_mask"][no_eos_full], 1)

    def test_build_labels_skips_eos_when_tokenizer_lacks_one(self) -> None:
        tok = TinyTokenizer()  # no eos_token_id attribute
        ex = model.SFTExample("Say hi.", "Hi there.")
        full_len = len(tok(model.format_example(ex)[1]).input_ids)

        batch = model.build_labels(tok, ex, max_len=12, mask_prompt=True)

        # Nothing appended -> everything past the response is padding/ignored.
        self.assertEqual(batch["labels"][full_len:], [model.IGNORE_INDEX] * (12 - full_len))

    def test_sft_loss_shifts_logits_and_ignores_masked_labels(self) -> None:
        batch = {
            "input_ids": torch.tensor([[1, 2, 3, 4]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1]]),
            "labels": torch.tensor([[model.IGNORE_INDEX, model.IGNORE_INDEX, 3, 4]]),
        }

        loss = model.sft_loss(TinyLM(), batch)

        self.assertLess(float(loss), 0.01)


if __name__ == "__main__":
    unittest.main()
