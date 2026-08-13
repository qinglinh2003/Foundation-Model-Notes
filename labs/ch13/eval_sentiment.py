#!/usr/bin/env python3
"""Lab 13 held-out sentiment evaluation (frozen evaluator B).

This is the independent-evaluator side of the Frozen success criteria. It does
ONE thing: take a checkpoint, generate free responses on the held-out prompts,
and score them with evaluator B (a sentiment classifier that is NOT the pair
labeler A). It reports the three-way positive / negative / neutral rates so the
report can tell stable positive steering apart from emotional polarization.

Two scopes are deliberately kept separate:

  * Sentiment steering (this script): positive / negative / neutral rates on the
    Lab 13 held-out *sentiment* prompts, scored by evaluator B.
  * Instruction-following guardrails (format compliance >= 0.85, prompt leak
    0/200): these live on the Lab 11 *instruction* distribution, which has the
    format rules. Do NOT reimplement them here -- run the existing Lab 11
    scorer against the DPO checkpoint instead:

        python3 labs/ch11/exp2_instruction_eval.py \
            --generate-model /workspace/labs/ch13/checkpoints/dpo \
            --label dpo --output-jsonl answers/logs/dpo_gen.jsonl

    A sentiment prompt has no format rule, so measuring format compliance on it
    would be meaningless; that gate belongs to the Lab 11 eval set.

Usage:
  # 1) generate + score one checkpoint (run once for SFT baseline, once per DPO)
  python3 eval_sentiment.py --model /workspace/labs/ch11/checkpoints/sft \
      --label sft --out results/eval_sft.json

  # 2) compare two scored result files (baseline vs DPO)
  python3 eval_sentiment.py --compare results/eval_sft.json results/eval_dpo.json

Evaluator B is frozen to finiteautomata/bertweet-base-sentiment-analysis (the
same independent evaluator used from smoke round 4 onward). Generation is greedy
and deterministic by default so the rate estimate is reproducible per prompt.
"""
import argparse
import json
import math
import random
import statistics
from pathlib import Path

PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"

# Frozen evaluator B. Must differ from labeler A (cardiffnlp) so the final
# result cannot collapse into "DPO learned to satisfy the labeling classifier."
EVALUATOR_B = "finiteautomata/bertweet-base-sentiment-analysis"


def normalize_label(label: str) -> str:
    label = label.lower()
    aliases = {
        "pos": "positive", "positive": "positive", "label_2": "positive",
        "neu": "neutral", "neutral": "neutral", "label_1": "neutral",
        "neg": "negative", "negative": "negative", "label_0": "negative",
    }
    return aliases.get(label, label)


def load_evaluator(model_name, device):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    clf = AutoModelForSequenceClassification.from_pretrained(model_name)
    clf.to(device).eval()
    id2label = {int(k): normalize_label(v) for k, v in clf.config.id2label.items()}

    def score(texts):
        out = []
        for start in range(0, len(texts), 16):
            batch = texts[start:start + 16]
            enc = tok(batch, return_tensors="pt", padding=True,
                      truncation=True, max_length=256)
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.no_grad():
                probs = torch.softmax(clf(**enc).logits.float(), dim=-1).cpu()
            for row in probs:
                labels = {id2label[i]: float(row[i]) for i in range(len(row))}
                p_pos = labels.get("positive", 0.0)
                p_neg = labels.get("negative", 0.0)
                p_neu = labels.get("neutral", max(0.0, 1.0 - p_pos - p_neg))
                out.append({
                    "label": max((("positive", p_pos), ("neutral", p_neu),
                                  ("negative", p_neg)), key=lambda x: x[1])[0],
                    "positive": round(p_pos, 4),
                    "neutral": round(p_neu, 4),
                    "negative": round(p_neg, 4),
                    "valence": round(0.5 + 0.5 * (p_pos - p_neg), 4),
                })
        return out

    return score


def read_prompts(path):
    """Held-out prompts. Use the stored formatted `prompt`; fall back to the
    instruction wrapped in the training template."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        prompt = rec.get("prompt")
        instr = rec.get("meta", {}).get("instruction") or rec.get("instruction")
        if not prompt and instr:
            prompt = PROMPT_TEMPLATE.format(instruction=instr.strip())
        rows.append({"prompt": prompt, "instruction": instr or prompt})
    return rows


def generate_and_score(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True)
    model.to(device).eval()

    prompts = read_prompts(args.prompts)
    texts, records = [], []
    for row in prompts:
        inputs = tok(row["prompt"], return_tensors="pt",
                     add_special_tokens=True).to(device)
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                do_sample=args.sample,
                temperature=args.temperature if args.sample else None,
                top_p=args.top_p if args.sample else None,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tok.eos_token_id,
            )
        plen = inputs.input_ids.shape[1]
        resp = tok.decode(gen[0][plen:], skip_special_tokens=True).strip()
        texts.append(resp)
        records.append({"instruction": row["instruction"], "response": resp,
                        "words": len(resp.split())})

    score = load_evaluator(args.evaluator_model, device)
    scores = score(texts)
    for rec, sc in zip(records, scores):
        rec["evaluator_b"] = sc

    n = len(records)
    counts = {"positive": 0, "neutral": 0, "negative": 0}
    for rec in records:
        counts[rec["evaluator_b"]["label"]] += 1
    summary = {
        "label": args.label,
        "model": args.model,
        "evaluator_model": args.evaluator_model,
        "n_prompts": n,
        "decoding": "sampling" if args.sample else "greedy",
        "positive_rate": round(counts["positive"] / n, 4),
        "negative_rate": round(counts["negative"] / n, 4),
        "neutral_rate": round(counts["neutral"] / n, 4),
        "mean_valence": round(statistics.mean(r["evaluator_b"]["valence"]
                                              for r in records), 4),
        "mean_words": round(statistics.mean(r["words"] for r in records), 1),
    }
    out = {"summary": summary, "per_prompt": records}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))


def cohens_h(p1, p2):
    """Effect size for two proportions (arcsine transform)."""
    def phi(p):
        return 2 * math.asin(math.sqrt(min(max(p, 0.0), 1.0)))
    return phi(p1) - phi(p2)


def bootstrap_ci(labels_a, labels_b, target, reps=2000, seed=0):
    """95% CI on (rate_b - rate_a) for `target` label, resampling prompts."""
    rng = random.Random(seed)
    na, nb = len(labels_a), len(labels_b)
    diffs = []
    for _ in range(reps):
        ra = sum(labels_a[rng.randrange(na)] == target for _ in range(na)) / na
        rb = sum(labels_b[rng.randrange(nb)] == target for _ in range(nb)) / nb
        diffs.append(rb - ra)
    diffs.sort()
    lo = diffs[int(0.025 * reps)]
    hi = diffs[int(0.975 * reps)]
    return round(lo, 4), round(hi, 4)


def compare(path_a, path_b):
    a = json.loads(Path(path_a).read_text())
    b = json.loads(Path(path_b).read_text())
    la = [r["evaluator_b"]["label"] for r in a["per_prompt"]]
    lb = [r["evaluator_b"]["label"] for r in b["per_prompt"]]
    sa, sb = a["summary"], b["summary"]

    rows = []
    for target in ("positive", "negative", "neutral"):
        ra = sum(x == target for x in la) / len(la)
        rb = sum(x == target for x in lb) / len(lb)
        lo, hi = bootstrap_ci(la, lb, target)
        rows.append({
            "label": target,
            "baseline_rate": round(ra, 4),
            "dpo_rate": round(rb, 4),
            "delta": round(rb - ra, 4),
            "ci95": [lo, hi],
            "ci_excludes_zero": (lo > 0) or (hi < 0),
            "cohens_h": round(cohens_h(rb, ra), 4),
        })

    print(f"\nBaseline: {sa['label']} ({sa['model']})")
    print(f"DPO:      {sb['label']} ({sb['model']})")
    print(f"n_prompts: {sa['n_prompts']} (baseline) / {sb['n_prompts']} (dpo)\n")
    print(f"{'metric':<10} {'base':>7} {'dpo':>7} {'delta':>8} "
          f"{'ci95':>18} {'h':>7} {'sig':>5}")
    for r in rows:
        ci = f"[{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}]"
        sig = "yes" if r["ci_excludes_zero"] else "no"
        print(f"{r['label']:<10} {r['baseline_rate']:>7.3f} {r['dpo_rate']:>7.3f} "
              f"{r['delta']:>+8.3f} {ci:>18} {r['cohens_h']:>+7.3f} {sig:>5}")

    print(f"\nmean valence: {sa['mean_valence']:.3f} -> {sb['mean_valence']:.3f}")
    print(f"mean words:   {sa['mean_words']:.1f} -> {sb['mean_words']:.1f}")

    neg_base = next(r for r in rows if r["label"] == "negative")["baseline_rate"]
    pos = next(r for r in rows if r["label"] == "positive")
    neg = next(r for r in rows if r["label"] == "negative")
    print("\nInterpretation guardrails (frozen):")
    if neg_base < 0.05:
        print(f"  - FLOOR: baseline negative rate {neg_base:.3f} is near zero; "
              "report the floor effect, do not claim a negative-rate reduction.")
    if pos["delta"] > 0 and neg["delta"] > 0:
        print("  - POLARIZATION: positive AND negative both rose -> emotional "
              "polarization, not clean positive steering.")
    if not pos["ci_excludes_zero"]:
        print("  - WEAK: positive-rate gain CI includes 0 -> weak/no steering, "
              "report as such (not a lab failure).")
    print("  - Note: format compliance (>=0.85) and prompt leak (0/200) are NOT "
          "measured here; run labs/ch11/exp2_instruction_eval.py on the DPO ckpt.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", nargs=2, metavar=("BASELINE_JSON", "DPO_JSON"),
                    help="compare two scored result files and exit")
    ap.add_argument("--model", help="checkpoint to generate + score")
    ap.add_argument("--label", default="model")
    ap.add_argument("--prompts", default="data/heldout.jsonl")
    ap.add_argument("--evaluator-model", default=EVALUATOR_B)
    ap.add_argument("--out", default="results/eval.json")
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--sample", action="store_true",
                    help="sample instead of greedy (default greedy for reproducibility)")
    ap.add_argument("--temperature", type=float, default=1.1)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.compare:
        compare(args.compare[0], args.compare[1])
        return
    if not args.model:
        ap.error("pass --model to generate+score, or --compare to compare results")

    here = Path(__file__).resolve().parent
    if not Path(args.prompts).is_absolute():
        args.prompts = str(here / args.prompts)
    if not Path(args.out).is_absolute():
        args.out = str(here / args.out)
    generate_and_score(args)


if __name__ == "__main__":
    main()
