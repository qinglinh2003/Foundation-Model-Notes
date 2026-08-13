#!/usr/bin/env bash
# Lab 12 Exp3 -- QLoRA (NF4) vs bf16 LoRA vs full SFT.
#   core arm:  train QLoRA r16 -> eval same rule-based format/leak gate as Exp1,
#              compare quality against bf16 LoRA r16 (Exp1 ckpt) and full_sft;
#              memory already measured in Exp0 (qlora 3.87G vs lora 9.99G).
#   opt arm :  NF4 vs FP4 reconstruction MSE on frozen base weights (§12.4).
# Quality metric = constrained format compliance (identical gate to Exp1/Exp2).
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-/workspace/.venv/bin/python}"
mkdir -p answers/logs results checkpoints

# --- Train QLoRA r16 (NF4, double-quant, bf16 compute) ---
echo "[exp3] train qlora_r16 (NF4) ..."
"$PY" train_peft.py --rank 16 --qlora \
    --out-dir checkpoints/qlora_r16 --mem-json results/mem_qlora_r16.json

# --- Generate frozen-eval answers for all three arms (like-for-like) ---
echo "[exp3] gen qlora_r16 ..."
"$PY" exp1_eval.py --model Qwen/Qwen2.5-3B --adapter checkpoints/qlora_r16 \
    --label qlora_r16 --out answers/logs/gen_qlora_r16.jsonl

echo "[exp3] gen lora_r16 (reuse Exp1 ckpt) ..."
"$PY" exp1_eval.py --model Qwen/Qwen2.5-3B --adapter checkpoints/lora_r16 \
    --label lora_r16 --out answers/logs/gen_lora_r16.jsonl

echo "[exp3] gen full_sft ..."
"$PY" exp1_eval.py --model checkpoints/full_sft \
    --label full_sft --out answers/logs/gen_full_sft.jsonl

# --- Score all three in one pass -> parity table ---
echo "[exp3] scoring ..."
"$PY" exp1_eval.py \
    --eval-jsonl answers/logs/gen_full_sft.jsonl \
    --eval-jsonl answers/logs/gen_lora_r16.jsonl \
    --eval-jsonl answers/logs/gen_qlora_r16.jsonl \
    --report answers/exp3_qlora.md --json-out results/exp3_qlora.json

# --- Optional arm: NF4 vs FP4 reconstruction error on frozen base weights ---
echo "[exp3] NF4 vs FP4 reconstruction MSE ..."
"$PY" recon_quant.py --json-out results/exp3_recon.json

echo "ALLEXP3DONE"
