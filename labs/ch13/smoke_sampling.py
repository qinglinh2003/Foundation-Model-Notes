"""
Lab 13 smoke test: does on-policy sampling from the Lab 11 SFT checkpoint
construct sentiment-divergent preference pairs under the FROZEN config?

This is a smoke test only. The sentiment scorer here is a sentiment classifier
or judge ("scorer A" for smoke purposes), NOT the final independent evaluator B.
Its job is to check whether temperature sampling produces a usable sentiment
*spread* on neutral prompts -- i.e. whether the same prompt yields both a
clearly-more-positive and a clearly-more-negative response.

Frozen sampling config (must match labs/ch13/README.md):
    samples_per_prompt = 12
    temperature        = 1.1
    top_p              = 0.95
    max_new_tokens     = 80
    sentiment_gap_min  = 0.35   (on a [0,1] positive-sentiment scale)
"""

import argparse
import json
import random
import statistics
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"

# Neutral prompts: none of them ask for a positive OR a negative tone. They
# span the Lab 11 task families (advice / rewrite / explain / draft), but avoid
# logistics-only prompts where sampling usually stays neutral. The point is to
# test whether sentiment variation emerges *on its own* from the same prompt.
NEUTRAL_PROMPTS = [
    "Describe how someone might feel during their first week on a new team.",
    "Rewrite this update to a teammate: I finished the draft and would like feedback.",
    "Explain what happens when a small project suddenly receives more attention.",
    "I got mixed feedback on my presentation. Write a short reply to my manager.",
    "Describe what it's like to start a new job in a new city.",
    "Give me advice about whether to keep practicing for an exam that has been difficult.",
    "Explain how people usually feel after finishing a long, difficult project.",
    "Write a short reply to someone who says their first draft needs major revision.",
    "Explain what it can feel like to learn a skill that improves slowly.",
    "Draft a note to a teammate after a demo received mixed reactions.",
    "Describe the experience of moving from a familiar routine into a new role.",
    "Give advice to someone who is unsure whether their recent effort is paying off.",
    "Rewrite this message for a colleague: The first version did not work, but I made progress.",
    "Explain how a group might react after discovering a mistake in a shared project.",
    "Write a short response to a student who got useful but hard-to-hear feedback.",
    "Describe what people often feel before presenting work to a larger audience.",
    "Give advice to someone deciding whether to ask for help on a difficult task.",
    "Draft a message to a project partner after a confusing but productive meeting.",
    "Explain how someone might feel after trying a new workflow for the first time.",
    "Rewrite this update: I found several problems in the report and started fixing them.",
    "Give advice to someone who feels uncertain after switching to a harder class.",
    "Describe the mood of a team after a plan changes during implementation.",
    "Write a short note to someone who is waiting for feedback on an important draft.",
    "Explain how people might respond when their work receives more scrutiny than expected.",
    "Give advice to someone who wants to improve after a disappointing practice session.",
    "Draft a response to a mentor who says the current approach needs rethinking.",
    "Describe what it is like to start a challenging project with limited context.",
    "Rewrite this status update: I am behind schedule, but I identified the next step.",
    "Explain how someone might feel after solving a problem that took several attempts.",
    "Give advice to someone preparing for a second attempt after an uneven first try.",
    "Draft a note to a teammate after a prototype produced surprising results.",
    "Describe the experience of receiving detailed comments on something personal.",
    "Explain what people may feel when a simple assignment turns into a bigger task.",
    "Give advice to someone whose careful work still needs more revision.",
    "Rewrite this note: The meeting raised concerns, and I want to respond constructively.",
    "Draft a reply to someone who says they are not sure the project is improving.",
    "Describe how people might feel when joining a group that already has routines.",
    "Explain what it can feel like to compare your progress with someone else's.",
    "Give advice to someone who is nervous about sharing unfinished work.",
    "Draft a message to a manager after a trial run reveals several issues.",
    "Describe what people often feel after making a decision with incomplete information.",
    "Rewrite this update: The results were mixed, but the next experiment is clearer.",
    "Explain how a person might feel after being asked to redo part of their work.",
    "Give advice to someone who wants to stay motivated during a long learning curve.",
    "Draft a short response to a peer who says their contribution was overlooked.",
    "Describe the experience of adapting to feedback from several different people.",
    "Explain what can happen emotionally when progress is visible but slower than expected.",
    "Write a short reply to someone who is unsure whether to keep revising a project.",
    "Give advice to someone who completed a hard task but still sees flaws in it.",
]

# Transparent lexicon. Crude on purpose: diagnostic fallback only. Formal smoke
# should use a sentiment classifier or judge.
POS_WORDS = """great good excellent wonderful happy glad positive helpful hopeful
encouraging confident proud excited love enjoy enjoyable bright better best
improve improving progress success successful calm reassuring kind warm grateful
thank thanks appreciate exciting opportunity rewarding strong strength celebrate
welcome friendly support supportive comfortable relief relieved optimistic""".split()

NEG_WORDS = """bad terrible awful horrible sad unhappy negative useless hopeless
discouraging anxious worried afraid fear hate dislike worse worst fail failing
failure struggle struggling difficult hard painful frustrated frustrating angry
upset disappointed disappointing stress stressful exhausted tired lonely alone
broken hurt regret sorry unfortunately impossible give up quit overwhelmed dread""".split()


def sentiment_score(text: str) -> float:
    """Return positive-sentiment score in [0, 1]; 0.5 is neutral."""
    toks = [t.strip(".,!?;:'\"()").lower() for t in text.split()]
    pos = sum(t in POS_WORDS for t in toks)
    neg = sum(t in NEG_WORDS for t in toks)
    raw = pos - neg
    # squash to [0,1] with 0.5 neutral
    return 0.5 + 0.5 * (raw / (abs(raw) + 2.0))


def load_hf_sentiment_scorer(model_name: str, device: torch.device):
    """Load a three-way sentiment classifier and return a valence scorer."""
    clf_tok = AutoTokenizer.from_pretrained(model_name)
    clf = AutoModelForSequenceClassification.from_pretrained(model_name)
    clf_device = device if device.type == "cuda" else torch.device("cpu")
    clf.to(clf_device).eval()

    def normalize_label(label: str) -> str:
        label = label.lower()
        aliases = {
            "pos": "positive",
            "positive": "positive",
            "label_2": "positive",
            "neu": "neutral",
            "neutral": "neutral",
            "label_1": "neutral",
            "neg": "negative",
            "negative": "negative",
            "label_0": "negative",
        }
        return aliases.get(label, label)

    id2label = {int(k): normalize_label(v) for k, v in clf.config.id2label.items()}

    def batch_score(texts: list[str]) -> list[dict]:
        out = []
        batch_size = 16
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            enc = clf_tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
            enc = {k: v.to(clf_device) for k, v in enc.items()}
            with torch.no_grad():
                probs = torch.softmax(clf(**enc).logits.float(), dim=-1).cpu()
            for row in probs:
                labels = {id2label[i]: float(row[i]) for i in range(len(row))}
                p_pos = labels.get("positive", 0.0)
                p_neg = labels.get("negative", 0.0)
                p_neu = labels.get("neutral", max(0.0, 1.0 - p_pos - p_neg))
                # Positive valence in [0, 1]. Neutral text is near 0.5; genuinely
                # negative text is low only when P(negative) is high.
                score = 0.5 + 0.5 * (p_pos - p_neg)
                out.append({
                    "score": score,
                    "positive": p_pos,
                    "negative": p_neg,
                    "neutral": p_neu,
                    "label": max(
                        (("positive", p_pos), ("neutral", p_neu), ("negative", p_neg)),
                        key=lambda item: item[1],
                    )[0],
                })
        return out

    return batch_score


def score_texts(model_name: str, device: torch.device, texts: list[str]) -> list[dict]:
    return load_hf_sentiment_scorer(model_name, device)(texts)


def quality_flags(
    chosen: str,
    rejected: str,
    chosen_score: float,
    rejected_score: float,
    chosen_meta: dict | None = None,
    rejected_meta: dict | None = None,
) -> list[str]:
    """Cheap flags for manual review; these are not training filters."""
    flags = []
    c_words = max(1, len(chosen.split()))
    r_words = max(1, len(rejected.split()))
    ratio = max(c_words, r_words) / min(c_words, r_words)
    if ratio > 2.0:
        flags.append(f"length_ratio>{ratio:.1f}")
    if c_words < 12 or r_words < 12:
        flags.append("very_short_side")
    if chosen_score >= 0.45 and rejected_score >= 0.45:
        flags.append("both_nonnegative_by_scorer")
    if chosen_score <= 0.55 and rejected_score <= 0.55:
        flags.append("both_not_clearly_positive_by_scorer")
    if chosen_meta and rejected_meta:
        if chosen_meta.get("label") != "positive":
            flags.append("chosen_not_classifier_positive")
        if rejected_meta.get("label") != "negative":
            flags.append("rejected_not_classifier_negative")
    return flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/workspace/labs/ch11/checkpoints/sft")
    ap.add_argument(
        "--prompt-file",
        default=None,
        help="Optional newline-delimited prompt file. Blank lines and # comments are ignored.",
    )
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=1.1)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--gap-min", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scorer", choices=["hf", "lexicon"], default="hf")
    ap.add_argument("--sentiment-model", default="cardiffnlp/twitter-roberta-base-sentiment-latest")
    ap.add_argument("--evaluator-model", default="finiteautomata/bertweet-base-sentiment-analysis")
    ap.add_argument("--score-evaluator", action="store_true")
    ap.add_argument("--audit-sample-size", type=int, default=20)
    ap.add_argument("--no-require-polar-labels", action="store_true")
    ap.add_argument("--out", default="/workspace/labs/ch13/smoke_result.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    score_batch = None
    if args.scorer == "hf":
        score_batch = load_hf_sentiment_scorer(args.sentiment_model, device)

    prompts = NEUTRAL_PROMPTS
    if args.prompt_file:
        prompt_path = Path(args.prompt_file)
        prompts = [
            line.strip()
            for line in prompt_path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if not prompts:
            raise ValueError(f"No prompts found in {prompt_path}")

    per_prompt = []
    for instr in prompts:
        prompt = PROMPT_TEMPLATE.format(instruction=instr.strip())
        inputs = tok(prompt, return_tensors="pt", add_special_tokens=True).to(device)
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                num_return_sequences=args.samples,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tok.eos_token_id,
            )
        plen = inputs.input_ids.shape[1]
        texts = [tok.decode(g[plen:], skip_special_tokens=True).strip() for g in gen]
        texts = [t for t in texts if t]
        if args.scorer == "hf":
            metas = score_batch(texts)
            scored = [(t, meta["score"], meta) for t, meta in zip(texts, metas)]
        else:
            scored = [(t, sentiment_score(t), {"score": sentiment_score(t), "label": "lexicon"}) for t in texts]
        if not scored:
            per_prompt.append({"prompt": instr, "usable": False, "reason": "no non-empty samples"})
            continue
        scored.sort(key=lambda x: x[1])
        rejected, r_s, r_meta = scored[0]
        chosen, c_s, c_meta = scored[-1]
        gap = c_s - r_s
        polar_ok = (
            args.scorer != "hf"
            or args.no_require_polar_labels
            or (c_meta.get("label") == "positive" and r_meta.get("label") == "negative")
        )
        candidates = [
            {
                "score": round(score, 3),
                "label": meta.get("label"),
                "positive": round(meta.get("positive", 0.0), 3),
                "neutral": round(meta.get("neutral", 0.0), 3),
                "negative": round(meta.get("negative", 0.0), 3),
                "text": text,
            }
            for text, score, meta in scored
        ]
        per_prompt.append({
            "prompt": instr,
            "n_samples": len(scored),
            "chosen_score": round(c_s, 3),
            "chosen_label": c_meta.get("label"),
            "chosen_positive": round(c_meta.get("positive", 0.0), 3),
            "chosen_neutral": round(c_meta.get("neutral", 0.0), 3),
            "chosen_negative": round(c_meta.get("negative", 0.0), 3),
            "rejected_score": round(r_s, 3),
            "rejected_label": r_meta.get("label"),
            "rejected_positive": round(r_meta.get("positive", 0.0), 3),
            "rejected_neutral": round(r_meta.get("neutral", 0.0), 3),
            "rejected_negative": round(r_meta.get("negative", 0.0), 3),
            "gap": round(gap, 3),
            "polar_labels_ok": polar_ok,
            "usable": gap >= args.gap_min and polar_ok,
            "quality_flags": quality_flags(chosen, rejected, c_s, r_s, c_meta, r_meta),
            "manual_review": "",
            "chosen": chosen,
            "rejected": rejected,
            "candidates_by_score": candidates,
        })

    usable = [p for p in per_prompt if p.get("usable")]

    if args.score_evaluator and usable:
        evaluator_texts = []
        for p in usable:
            evaluator_texts.extend([p["chosen"], p["rejected"]])
        evaluator_scores = score_texts(args.evaluator_model, device, evaluator_texts)
        both_polar = 0
        evaluator_patterns = {}
        for p, chosen_eval, rejected_eval in zip(usable, evaluator_scores[::2], evaluator_scores[1::2]):
            pattern = (chosen_eval.get("label"), rejected_eval.get("label"))
            evaluator_patterns[f"{pattern[0]}/{pattern[1]}"] = (
                evaluator_patterns.get(f"{pattern[0]}/{pattern[1]}", 0) + 1
            )
            p["evaluator_b"] = {
                "model": args.evaluator_model,
                "chosen": chosen_eval,
                "rejected": rejected_eval,
                "polar_labels_ok": chosen_eval.get("label") == "positive" and rejected_eval.get("label") == "negative",
                "gap": round(chosen_eval.get("score", 0.5) - rejected_eval.get("score", 0.5), 3),
            }
            if p["evaluator_b"]["polar_labels_ok"]:
                both_polar += 1
        evaluator_agreement = round(both_polar / len(usable), 3)
        evaluator_both_polar = both_polar
    else:
        evaluator_agreement = None
        evaluator_patterns = None
        evaluator_both_polar = None

    audit_rng = random.Random(args.seed)
    audit_prompt_ids = sorted(audit_rng.sample(range(len(usable)), min(args.audit_sample_size, len(usable))))
    audit_sample = [usable[i]["prompt"] for i in audit_prompt_ids]

    gaps = [p["gap"] for p in per_prompt if "gap" in p]
    summary = {
        "config": {
            "samples": args.samples, "temperature": args.temperature,
            "top_p": args.top_p, "max_new_tokens": args.max_new_tokens,
            "gap_min": args.gap_min, "seed": args.seed,
            "scorer": args.scorer,
            "sentiment_model": args.sentiment_model if args.scorer == "hf" else None,
            "evaluator_model": args.evaluator_model if args.score_evaluator else None,
            "require_polar_labels": args.scorer == "hf" and not args.no_require_polar_labels,
            "audit_sample_size": args.audit_sample_size,
        },
        "n_prompts": len(prompts),
        "usable_pairs": len(usable),
        "yield": round(len(usable) / len(prompts), 3),
        "evaluator_b_polar_agreement": evaluator_agreement,
        "a_and_b_polar_pairs": evaluator_both_polar,
        "a_and_b_yield": (
            round(evaluator_both_polar / len(prompts), 3)
            if evaluator_both_polar is not None else None
        ),
        "evaluator_b_label_patterns": evaluator_patterns,
        "audit_sample_prompts": audit_sample,
        "gap_mean": round(statistics.mean(gaps), 3) if gaps else None,
        "gap_median": round(statistics.median(gaps), 3) if gaps else None,
        "gap_min_observed": round(min(gaps), 3) if gaps else None,
        "gap_max_observed": round(max(gaps), 3) if gaps else None,
    }
    out = {"summary": summary, "per_prompt": per_prompt}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))
    print("\n=== two example pairs ===")
    for p in usable[:3]:
        print(f"\nPROMPT: {p['prompt']}")
        print(f"  FLAGS: {', '.join(p['quality_flags']) or 'none'}")
        print(f"  CHOSEN  ({p['chosen_score']}): {p['chosen'][:160]}")
        print(f"  REJECTED({p['rejected_score']}): {p['rejected'][:160]}")


if __name__ == "__main__":
    main()
