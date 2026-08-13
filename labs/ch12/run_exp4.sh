#!/usr/bin/env bash
# Lab 12 Exp4 -- knowledge-injection boundary (the honest failure).
#   Train each method on the SAME novel synthetic-facts set, then measure
#   held-out fact recall. Expected: instruction-following parity (Exp1) but an
#   injection gap -- low-rank LoRA trails full SFT on writing new facts, and the
#   gap shrinks as r grows. Base (untrained) control proves the facts are novel.
# Metric = held-out recall (canonical answer present in the response), NOT the
# format gate used in Exp1-3.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-/workspace/.venv/bin/python}"
EPOCHS="${EPOCHS:-8}"
BASE="Qwen/Qwen2.5-3B"
mkdir -p answers/logs results checkpoints

# --- 0. Generate the novel synthetic facts (train + held-out eval) ---
echo "[exp4] generating synthetic facts ..."
"$PY" gen_synth_facts.py --n-entities 60 --seed 0

DATA=data/synth_train.jsonl

# --- 1. Base control: no training -> recall must be ~0 (facts are novel) ---
echo "[exp4] gen base control (no train) ..."
"$PY" exp4_inject_eval.py --model "$BASE" \
    --label base --out answers/logs/gen_inject_base.jsonl

# --- 2. full-SFT injection arm (all params) ---
echo "[exp4] train full_sft_inject ($EPOCHS ep) ..."
"$PY" train_full_sft.py --data "$DATA" \
    --out-dir checkpoints/inject_full_sft --epochs "$EPOCHS"
"$PY" exp4_inject_eval.py --model checkpoints/inject_full_sft \
    --label full_sft --out answers/logs/gen_inject_full_sft.jsonl

# --- 3. LoRA rank sweep injection arms (capacity ladder) ---
for R in 8 32 64; do
  echo "[exp4] train inject LoRA r=$R ($EPOCHS ep) ..."
  "$PY" train_peft.py --data "$DATA" --rank "$R" --epochs "$EPOCHS" \
      --out-dir checkpoints/inject_lora_r$R
  "$PY" exp4_inject_eval.py --model "$BASE" --adapter checkpoints/inject_lora_r$R \
      --label lora_r$R --out answers/logs/gen_inject_lora_r$R.jsonl
  rm -rf checkpoints/inject_lora_r$R
done

# --- 4. QLoRA r16 injection arm (4-bit base) ---
echo "[exp4] train inject QLoRA r16 ($EPOCHS ep) ..."
"$PY" train_peft.py --data "$DATA" --rank 16 --qlora --epochs "$EPOCHS" \
    --out-dir checkpoints/inject_qlora_r16
"$PY" exp4_inject_eval.py --model "$BASE" --adapter checkpoints/inject_qlora_r16 \
    --label qlora_r16 --out answers/logs/gen_inject_qlora_r16.jsonl
rm -rf checkpoints/inject_qlora_r16

# --- 5. Score every arm in one pass -> recall-vs-rank curve ---
echo "[exp4] scoring ..."
"$PY" exp4_inject_eval.py \
    --eval-jsonl answers/logs/gen_inject_base.jsonl \
    --eval-jsonl answers/logs/gen_inject_full_sft.jsonl \
    --eval-jsonl answers/logs/gen_inject_lora_r8.jsonl \
    --eval-jsonl answers/logs/gen_inject_lora_r32.jsonl \
    --eval-jsonl answers/logs/gen_inject_lora_r64.jsonl \
    --eval-jsonl answers/logs/gen_inject_qlora_r16.jsonl \
    --report answers/exp4_injection.md --json-out results/exp4_injection.json

echo "ALLEXP4DONE"
