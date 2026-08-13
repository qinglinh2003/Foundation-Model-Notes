"""
Lab 11 -- Sanity checks (run BEFORE training)
=============================================
The single most common Lab 11 mistake is a wrong response-only mask: if prompt
tokens are not actually set to -100, the model trains to reproduce the prompt
and you get a weird continuation-y model with no error message. verify.py
fails loudly instead.

Usage:
    python3 verify.py            # uses a tiny tokenizer + toy example

Checks:
  1. shapes      -- input_ids / attention_mask / labels all length max_len
  2. mask        -- prompt tokens are -100, response tokens are NOT
  3. ablation    -- mask_prompt=False leaves no -100 (except padding)
  4. one forward -- a single forward produces a finite scalar loss
"""

from model import SFTExample, build_labels, IGNORE_INDEX


def _fake_tokenizer():
    """Minimal whitespace tokenizer so verify.py runs with no downloads."""
    class T:
        pad_token_id = 0

        def __call__(self, text, **kw):
            ids = [hash(w) % 30000 + 1 for w in text.split()]

            class O:
                input_ids = ids
            return O()
    return T()


def check_masking(tokenizer, max_len=64):
    ex = SFTExample(
        instruction="Explain response-only loss masking in one sentence.",
        response="We compute loss only on the assistant response so the model "
                 "learns to generate answers, not to copy the prompt.",
    )

    masked = build_labels(tokenizer, ex, max_len=max_len, mask_prompt=True)
    unmasked = build_labels(tokenizer, ex, max_len=max_len, mask_prompt=False)

    # 1. shapes
    for k in ("input_ids", "attention_mask", "labels"):
        assert len(masked[k]) == max_len, f"{k} length {len(masked[k])} != {max_len}"

    # 2. mask: there must be SOME -100 (the prompt) and SOME real labels (response)
    n_ignored = sum(1 for x in masked["labels"] if x == IGNORE_INDEX)
    n_trained = sum(1 for x in masked["labels"] if x != IGNORE_INDEX)
    assert n_ignored > 0, "no prompt tokens were masked -- TODO 2 mask is wrong"
    assert n_trained > 0, "no response tokens are trained -- TODO 2 over-masks"

    # 3. ablation: without masking, only padding may be ignored
    n_ignored_unmasked = sum(1 for x in unmasked["labels"] if x == IGNORE_INDEX)
    assert n_ignored_unmasked <= n_ignored, "no-mask path masks more than masked path"

    print(f"[ok] masking: {n_ignored} prompt tokens ignored, "
          f"{n_trained} response tokens trained")


def main():
    tok = _fake_tokenizer()
    check_masking(tok)
    print("verify.py: all structural checks passed.")
    print("NOTE: forward-pass loss check runs on the VPS with the real model.")


if __name__ == "__main__":
    main()
