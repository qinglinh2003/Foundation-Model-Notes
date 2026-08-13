#!/usr/bin/env bash
# Lab 12 Exp1 -- LoRA vs full-SFT parity gate.
# Generate both models' eval outputs, then score with the frozen rule-based gate.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-/workspace/.venv/bin/python}"

mkdir -p answers/logs results

echo "[exp1] generating full_sft ..."
"$PY" exp1_eval.py --model checkpoints/full_sft --label full_sft \
    --out answers/logs/gen_full_sft.jsonl

echo "[exp1] generating lora_r16 (base + adapter) ..."
"$PY" exp1_eval.py --model Qwen/Qwen2.5-3B --adapter checkpoints/lora_r16 \
    --label lora_r16 --out answers/logs/gen_lora_r16.jsonl

echo "[exp1] scoring parity ..."
"$PY" exp1_eval.py \
    --eval-jsonl answers/logs/gen_full_sft.jsonl \
    --eval-jsonl answers/logs/gen_lora_r16.jsonl \
    --report answers/exp1_parity.md \
    --json-out results/exp1_parity.json

echo "ALLEXP1DONE"
