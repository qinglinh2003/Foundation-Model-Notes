#!/usr/bin/env python3
"""Lab 13 Exp2: fixed-set likelihood-displacement measurement.

The in-training logps/chosen trajectory is confounded by minibatch composition
(each logged step is a different set of examples). To diagnose likelihood
displacement cleanly we score the SAME frozen pairs under both the reference
(SFT) and the trained policy (DPO), so any change in logp(chosen)/logp(rejected)
is attributable to training, not to which examples landed in a batch.

For each side (chosen / rejected) we report mean total completion logp and mean
per-token logp. Displacement = logp_dpo(chosen) drops below logp_sft(chosen)
even as the chosen-vs-rejected margin grows.
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def completion_logp(model, tok, prompt: str, completion: str, device) -> tuple[float, int]:
    """Sum of token log-probs of `completion` given `prompt`, plus token count.

    Matches training-time formatting: prompt tokenized with special tokens, the
    completion tokens appended without a second BOS. Only completion tokens are
    scored (prompt is masked).
    """
    prompt_ids = tok(prompt, add_special_tokens=True).input_ids
    comp_ids = tok(completion, add_special_tokens=False).input_ids
    if len(comp_ids) == 0:
        return 0.0, 0
    input_ids = torch.tensor([prompt_ids + comp_ids], device=device)
    with torch.no_grad():
        logits = model(input_ids).logits[0]  # [seq, vocab]
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    total = 0.0
    # predict token t from position t-1; score only completion positions
    start = len(prompt_ids)
    for t in range(start, input_ids.shape[1]):
        total += logprobs[t - 1, input_ids[0, t]].item()
    return total, len(comp_ids)


def score_model(model_path, tok, pairs, device):
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    model.eval()
    out = {"chosen_total": [], "chosen_tok": [], "rejected_total": [], "rejected_tok": []}
    for p in pairs:
        ct, cn = completion_logp(model, tok, p["prompt"], p["chosen"], device)
        rt, rn = completion_logp(model, tok, p["prompt"], p["rejected"], device)
        out["chosen_total"].append(ct)
        out["chosen_tok"].append(ct / max(cn, 1))
        out["rejected_total"].append(rt)
        out["rejected_tok"].append(rt / max(rn, 1))
    del model
    torch.cuda.empty_cache()
    return out


def mean(xs):
    return sum(xs) / len(xs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="/workspace/labs/ch11/checkpoints/sft")
    ap.add_argument("--policy", default="/workspace/labs/ch13/checkpoints/dpo_lr5e6")
    ap.add_argument("--data", default="data/heldout.jsonl")
    ap.add_argument("--out", default="results/displacement_fixedset.json")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    data_path = args.data if Path(args.data).is_absolute() else str(here / args.data)
    pairs = [json.loads(l) for l in open(data_path)]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(args.ref, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    ref = score_model(args.ref, tok, pairs, device)
    pol = score_model(args.policy, tok, pairs, device)

    rep = {"n": len(pairs), "data": args.data}
    for key in ("chosen_total", "rejected_total", "chosen_tok", "rejected_tok"):
        rep[f"sft_{key}"] = mean(ref[key])
        rep[f"dpo_{key}"] = mean(pol[key])
        rep[f"delta_{key}"] = mean(pol[key]) - mean(ref[key])
    rep["sft_margin_total"] = rep["sft_chosen_total"] - rep["sft_rejected_total"]
    rep["dpo_margin_total"] = rep["dpo_chosen_total"] - rep["dpo_rejected_total"]
    rep["margin_shift_total"] = rep["dpo_margin_total"] - rep["sft_margin_total"]

    out_path = args.out if Path(args.out).is_absolute() else str(here / args.out)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(rep, f, indent=2)

    print(f"n={rep['n']}  data={args.data}")
    print("--- mean total completion logp ---")
    print(f"chosen   : SFT {rep['sft_chosen_total']:9.2f}  DPO {rep['dpo_chosen_total']:9.2f}  delta {rep['delta_chosen_total']:+8.2f}")
    print(f"rejected : SFT {rep['sft_rejected_total']:9.2f}  DPO {rep['dpo_rejected_total']:9.2f}  delta {rep['delta_rejected_total']:+8.2f}")
    print(f"margin   : SFT {rep['sft_margin_total']:9.2f}  DPO {rep['dpo_margin_total']:9.2f}  shift {rep['margin_shift_total']:+8.2f}")
    print("--- mean per-token logp (length-controlled) ---")
    print(f"chosen   : SFT {rep['sft_chosen_tok']:9.4f}  DPO {rep['dpo_chosen_tok']:9.4f}  delta {rep['delta_chosen_tok']:+8.4f}")
    print(f"rejected : SFT {rep['sft_rejected_tok']:9.4f}  DPO {rep['dpo_rejected_tok']:9.4f}  delta {rep['delta_rejected_tok']:+8.4f}")
    print("ALLDONE")


if __name__ == "__main__":
    main()
