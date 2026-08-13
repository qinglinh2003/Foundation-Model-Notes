#!/usr/bin/env python3
"""Lab 13 Exp3: DPO implicit reward / Bradley-Terry pairwise accuracy.

DPO defines an implicit reward for any completion y given prompt x:

    r_hat(x, y) = beta * ( log pi_theta(y|x) - log pi_ref(y|x) )

A pair (chosen, rejected) is "correctly ranked" by this implicit reward when
r_hat(chosen) > r_hat(rejected). Because the shared log Z(x) cancels in the
difference, the implied Bradley-Terry preference probability is

    P_BT(chosen > rejected) = sigmoid( r_hat(chosen) - r_hat(rejected) )
                            = sigmoid( beta * (margin_dpo - margin_ref) )

where margin = log pi(chosen) - log pi(rejected). We score the SAME frozen pairs
under the reference (SFT) and the trained policy (DPO), so the implicit reward is
attributable to training. We report on:

  - train (n=296): the optimized set; pairwise accuracy should be high (fit).
  - held-out (n=100): generalization of the learned preference ordering.

This reuses the exact completion-logp convention as score_logps.py (only
completion tokens scored, prompt masked, training-time tokenization).
"""
import argparse
import json
import math
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def completion_logp(model, tok, prompt: str, completion: str, device) -> float:
    """Sum of token log-probs of `completion` given `prompt` (prompt masked)."""
    prompt_ids = tok(prompt, add_special_tokens=True).input_ids
    comp_ids = tok(completion, add_special_tokens=False).input_ids
    if len(comp_ids) == 0:
        return 0.0
    input_ids = torch.tensor([prompt_ids + comp_ids], device=device)
    with torch.no_grad():
        logits = model(input_ids).logits[0]
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    total = 0.0
    start = len(prompt_ids)
    for t in range(start, input_ids.shape[1]):
        total += logprobs[t - 1, input_ids[0, t]].item()
    return total


def score_model(model_path, tok, pairs, device):
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    model.eval()
    chosen, rejected = [], []
    for p in pairs:
        chosen.append(completion_logp(model, tok, p["prompt"], p["chosen"], device))
        rejected.append(completion_logp(model, tok, p["prompt"], p["rejected"], device))
    del model
    torch.cuda.empty_cache()
    return chosen, rejected


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def bootstrap_ci(vals, fn, n=10000, seed=0):
    rng = random.Random(seed)
    m = len(vals)
    stats = []
    for _ in range(n):
        sample = [vals[rng.randrange(m)] for _ in range(m)]
        stats.append(fn(sample))
    stats.sort()
    lo = stats[int(0.025 * n)]
    hi = stats[int(0.975 * n)]
    return lo, hi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="/workspace/labs/ch11/checkpoints/sft")
    ap.add_argument("--policy", default="/workspace/labs/ch13/checkpoints/dpo_lr5e6")
    ap.add_argument("--data", default="data/heldout.jsonl")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--out", default="results/exp3_implicit_reward.json")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    data_path = args.data if Path(args.data).is_absolute() else str(here / args.data)
    pairs = [json.loads(l) for l in open(data_path)]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(args.ref, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    ref_c, ref_r = score_model(args.ref, tok, pairs, device)
    pol_c, pol_r = score_model(args.policy, tok, pairs, device)

    beta = args.beta
    per_pair = []
    for i in range(len(pairs)):
        r_chosen = beta * (pol_c[i] - ref_c[i])
        r_rejected = beta * (pol_r[i] - ref_r[i])
        # reference (SFT) implicit reward margin is 0 by construction;
        # the DPO implicit reward margin is what's learned:
        rhat_margin = r_chosen - r_rejected
        bt_prob = sigmoid(rhat_margin)
        # SFT/ref BT prob uses the raw SFT margin under a beta=1 BT read of the
        # base model's own preference (sanity baseline, not the DPO reward):
        sft_margin = ref_c[i] - ref_r[i]
        per_pair.append({
            "r_chosen": r_chosen,
            "r_rejected": r_rejected,
            "rhat_margin": rhat_margin,
            "bt_prob": bt_prob,
            "correct": rhat_margin > 0,
            "sft_margin_raw": sft_margin,
        })

    n = len(per_pair)
    correct = [1.0 if pp["correct"] else 0.0 for pp in per_pair]
    bt_probs = [pp["bt_prob"] for pp in per_pair]
    rhat_margins = [pp["rhat_margin"] for pp in per_pair]
    # baseline: how often does the SFT model itself already rank chosen>rejected?
    sft_correct = [1.0 if pp["sft_margin_raw"] > 0 else 0.0 for pp in per_pair]

    acc = sum(correct) / n
    acc_lo, acc_hi = bootstrap_ci(correct, lambda s: sum(s) / len(s))
    sft_acc = sum(sft_correct) / n
    sft_acc_lo, sft_acc_hi = bootstrap_ci(sft_correct, lambda s: sum(s) / len(s))
    mean_bt = sum(bt_probs) / n
    mean_margin = sum(rhat_margins) / n

    rep = {
        "n": n,
        "data": args.data,
        "beta": beta,
        "ref": args.ref,
        "policy": args.policy,
        "pairwise_accuracy": acc,
        "pairwise_accuracy_ci95": [acc_lo, acc_hi],
        "sft_baseline_accuracy": sft_acc,
        "sft_baseline_accuracy_ci95": [sft_acc_lo, sft_acc_hi],
        "mean_bt_prob": mean_bt,
        "mean_rhat_margin": mean_margin,
        "per_pair": per_pair,
    }

    out_path = args.out if Path(args.out).is_absolute() else str(here / args.out)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(rep, f, indent=2)

    print(f"n={n}  data={args.data}  beta={beta}")
    print(f"DPO implicit-reward pairwise accuracy : {acc:.3f}  CI95 [{acc_lo:.3f}, {acc_hi:.3f}]")
    print(f"SFT-self baseline    pairwise accuracy : {sft_acc:.3f}  CI95 [{sft_acc_lo:.3f}, {sft_acc_hi:.3f}]")
    print(f"mean BT preference prob P(chosen>rej)  : {mean_bt:.3f}")
    print(f"mean implicit-reward margin (r_hat)    : {mean_margin:+.4f}")
    print("ALLDONE")


if __name__ == "__main__":
    main()
