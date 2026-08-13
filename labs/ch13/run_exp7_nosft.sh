#!/usr/bin/env bash
# Lab 13 Exp7: no-SFT / base-DPO ablation. "What does the SFT step buy?"
# Single new leg: policy init = reference = RAW BASE (Qwen2.5-3B base, NOT the
# masked SFT used everywhere else). Everything else frozen at the headline config
# (data/train.jsonl, beta=0.1, lr=5e-6, 3 epochs, seed=42).
#
# NOTE on interpretation: this moves BOTH policy init AND reference off the SFT
# anchor at once, so it is NOT the clean reference-sensitivity test (that is Exp5,
# which holds policy init = masked SFT and only swaps the frozen reference). Exp7
# answers a different, standalone question -- whether SFT is optional in the
# SFT->DPO pipeline -- and must be reported separately from Exp5.
#
# Per leg: train (with --log-history trajectory) -> held-out sentiment eval ->
#   compare vs SFT -> Lab11 format/leak gate -> fixed-set logp before/after on
#   BOTH heldout and train (ref=base vs policy=base-DPO; the load-bearing
#   displacement discriminant: does chosen logp drop this time?) ->
#   implicit reward (ref=base) -> delete checkpoint (disk-safe).
set -e
cd /workspace/labs/ch13
PY=/venv/main/bin/python
BASE=Qwen/Qwen2.5-3B
SFT=/workspace/labs/ch11/checkpoints/sft
RUNLOG=results/exp7_nosft.runlog
: > "$RUNLOG"

TAG="basedpo"
CKPT="checkpoints/dpo_${TAG}"
EVAL="results/eval_dpo_${TAG}.json"

echo "=== ${TAG}: train (policy=base, reference=base) ===" | tee -a "$RUNLOG"
$PY train_dpo.py \
  --train data/train.jsonl --output "$CKPT" \
  --policy "$BASE" --reference "$BASE" \
  --beta 0.1 --epochs 3 --lr 5e-6 --seed 42 \
  --log-history "results/displacement_${TAG}.json" >> "$RUNLOG" 2>&1

echo "=== ${TAG}: held-out sentiment eval ===" | tee -a "$RUNLOG"
$PY eval_sentiment.py \
  --model "$CKPT" --label "dpo_${TAG}" \
  --out "$EVAL" >> "$RUNLOG" 2>&1

echo "=== ${TAG}: compare vs SFT ===" | tee -a "$RUNLOG"
$PY eval_sentiment.py \
  --compare results/eval_sft.json "$EVAL" \
  > "results/compare_${TAG}.txt" 2>> "$RUNLOG"
cat "results/compare_${TAG}.txt" | tee -a "$RUNLOG"

echo "=== ${TAG}: Lab11 format/leak gate ===" | tee -a "$RUNLOG"
( cd /workspace/labs/ch11 && $PY exp2_instruction_eval.py \
    --generate-model "/workspace/labs/ch13/${CKPT}" --label "dpo_${TAG}" \
    --output-jsonl "answers/logs/gen_dpo_${TAG}.jsonl" \
    --eval-jsonl "answers/logs/sft_eval_v3.jsonl" \
    --report "answers/exp2_dpo_${TAG}_vs_sft.md" ) >> "$RUNLOG" 2>&1

echo "=== ${TAG}: fixed-set logp before/after (heldout) ===" | tee -a "$RUNLOG"
$PY score_logps.py \
  --ref "$BASE" --policy "$CKPT" \
  --data data/heldout.jsonl \
  --out "results/displacement_fixedset_${TAG}_heldout.json" >> "$RUNLOG" 2>&1

echo "=== ${TAG}: fixed-set logp before/after (train) ===" | tee -a "$RUNLOG"
$PY score_logps.py \
  --ref "$BASE" --policy "$CKPT" \
  --data data/train.jsonl \
  --out "results/displacement_fixedset_${TAG}_train.json" >> "$RUNLOG" 2>&1

echo "=== ${TAG}: implicit reward (ref=base, its training reference) ===" | tee -a "$RUNLOG"
$PY exp3_implicit_reward.py \
  --ref "$BASE" --policy "$CKPT" \
  --data data/heldout.jsonl --beta 0.1 \
  --out "results/exp3_implicit_reward_${TAG}.json" >> "$RUNLOG" 2>&1

echo "=== ${TAG}: free checkpoint ===" | tee -a "$RUNLOG"
rm -rf "$CKPT"
echo "ALLEXP7DONE" | tee -a "$RUNLOG"
