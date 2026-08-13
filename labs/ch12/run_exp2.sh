#!/usr/bin/env bash
# Lab 12 Exp2 -- rank sweep (alpha/r=2 held fixed) + alpha/r trap (alpha fixed).
# Per rank: train LoRA -> generate frozen-eval answers -> drop adapter.
# Quality metric = constrained format compliance (same gate as Exp1).
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-/workspace/.venv/bin/python}"
mkdir -p answers/logs results checkpoints/tmp

train_gen () {  # RANK  ALPHA_ARGS  LABEL
  local rank="$1"; local alpha_args="$2"; local label="$3"
  local ckpt="checkpoints/tmp/${label}"
  echo "[exp2] train ${label} (r=${rank} ${alpha_args:-alpha=2r}) ..."
  # shellcheck disable=SC2086
  "$PY" train_peft.py --rank "$rank" $alpha_args \
      --out-dir "$ckpt" --mem-json "results/mem_${label}.json"
  echo "[exp2] gen ${label} ..."
  "$PY" exp1_eval.py --model Qwen/Qwen2.5-3B --adapter "$ckpt" \
      --label "$label" --out "answers/logs/gen_${label}.jsonl"
  rm -rf "$ckpt"
}

# --- Main sweep: alpha = 2*r  (alpha/r = 2 held fixed) ---
for r in 1 2 4 8 32 64; do
  train_gen "$r" "" "main_r${r}"
done
# r=16 main point: reuse the Exp1 headline lora_r16 checkpoint (no retrain).
echo "[exp2] gen main_r16 (reuse lora_r16) ..."
"$PY" exp1_eval.py --model Qwen/Qwen2.5-3B --adapter checkpoints/lora_r16 \
    --label main_r16 --out answers/logs/gen_main_r16.jsonl

# --- alpha/r trap: alpha fixed = 16 regardless of r (scaling entangled) ---
for r in 4 8 16 32; do
  train_gen "$r" "--alpha-fixed 16" "trap_r${r}"
done

# --- Score everything in one pass -> quality-vs-rank table ---
echo "[exp2] scoring all ..."
ARGS=()
for f in answers/logs/gen_main_r1.jsonl answers/logs/gen_main_r2.jsonl \
         answers/logs/gen_main_r4.jsonl answers/logs/gen_main_r8.jsonl \
         answers/logs/gen_main_r16.jsonl answers/logs/gen_main_r32.jsonl \
         answers/logs/gen_main_r64.jsonl \
         answers/logs/gen_trap_r4.jsonl answers/logs/gen_trap_r8.jsonl \
         answers/logs/gen_trap_r16.jsonl answers/logs/gen_trap_r32.jsonl; do
  ARGS+=(--eval-jsonl "$f")
done
"$PY" exp1_eval.py "${ARGS[@]}" \
    --report answers/exp2_ranksweep.md --json-out results/exp2_ranksweep.json

echo "ALLEXP2DONE"
