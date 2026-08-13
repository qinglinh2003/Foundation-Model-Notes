#!/usr/bin/env bash
# Lab 12 Exp4 LoRA SWEEP -- dense-paraphrase recipe (13 records/fact, 10 ep).
#   full-SFT (0.929) + base (0.000) were already produced by run_exp4_calib.sh;
#   their gen logs are on disk, so we DO NOT retrain them here. This script only
#   trains the capacity ladder -- LoRA r8/r32/r64 + QLoRA r16 -- on the SAME
#   synth_train.jsonl, then scores all 6 arms into one recall-vs-rank curve.
#   User decision: keep full-SFT high; the gap is expected to open on the LoRA
#   side (low-rank trails on writing new facts), so no recalibration.
# Same eval/scorer as run_exp4.sh: held-out phrasing, novel answers, nothing relaxed.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-/workspace/.venv/bin/python}"
EPOCHS="${EPOCHS:-10}"
BASE="Qwen/Qwen2.5-3B"
DATA=data/synth_train.jsonl
mkdir -p answers/logs results checkpoints

# Guard: reuse existing base + full_sft gen logs from the calib run.
for f in answers/logs/gen_inject_base.jsonl answers/logs/gen_inject_full_sft.jsonl; do
  [ -s "$f" ] || { echo "[exp4-lora] MISSING $f -- run calib first"; exit 1; }
done
echo "[exp4-lora] reusing base + full_sft gen logs (no retrain)"

# --- LoRA rank sweep injection arms (capacity ladder) ---
for R in 8 32 64; do
  echo "[exp4-lora] train inject LoRA r=$R ($EPOCHS ep) ..."
  "$PY" train_peft.py --data "$DATA" --rank "$R" --epochs "$EPOCHS" \
      --out-dir checkpoints/inject_lora_r$R
  "$PY" exp4_inject_eval.py --model "$BASE" --adapter checkpoints/inject_lora_r$R \
      --label lora_r$R --out answers/logs/gen_inject_lora_r$R.jsonl
  rm -rf checkpoints/inject_lora_r$R
done

# --- QLoRA r16 injection arm (4-bit base) ---
echo "[exp4-lora] train inject QLoRA r16 ($EPOCHS ep) ..."
"$PY" train_peft.py --data "$DATA" --rank 16 --qlora --epochs "$EPOCHS" \
    --out-dir checkpoints/inject_qlora_r16
"$PY" exp4_inject_eval.py --model "$BASE" --adapter checkpoints/inject_qlora_r16 \
    --label qlora_r16 --out answers/logs/gen_inject_qlora_r16.jsonl
rm -rf checkpoints/inject_qlora_r16

# --- Score every arm in one pass -> recall-vs-rank curve ---
echo "[exp4-lora] scoring all 6 arms ..."
"$PY" exp4_inject_eval.py \
    --eval-jsonl answers/logs/gen_inject_base.jsonl \
    --eval-jsonl answers/logs/gen_inject_full_sft.jsonl \
    --eval-jsonl answers/logs/gen_inject_lora_r8.jsonl \
    --eval-jsonl answers/logs/gen_inject_lora_r32.jsonl \
    --eval-jsonl answers/logs/gen_inject_lora_r64.jsonl \
    --eval-jsonl answers/logs/gen_inject_qlora_r16.jsonl \
    --report answers/exp4_injection.md --json-out results/exp4_injection.json

echo "ALLEXP4DONE"
