#!/usr/bin/env bash
# Lab 13 Exp6: beta / over-optimization sweep (forward steering).
# Sweep beta in {0.05, 0.50}; beta=0.10 reuses the headline dpo_lr5e6
#   (sentiment eval results/eval_dpo_lr5e6.json + existing Lab11 gate 0.892,
#    margin trajectory results/displacement_fwd_lr5e6.json).
# Working config otherwise fixed = forward headline: lr=5e-6, 3 epochs, seed=42,
#   clean data/train.jsonl, policy=ref=masked SFT.
# Per point: train (+log-history for margin curve) -> held-out sentiment eval ->
#   compare vs SFT -> Lab11 format/leak gate -> delete checkpoint (disk-safe).
set -e
cd /workspace/labs/ch13
PY=/venv/main/bin/python
RUNLOG=results/exp6_beta.runlog
: > "$RUNLOG"

for B in 0.05 0.50; do
  TAG="b${B}"
  CKPT="checkpoints/dpo_${TAG}"
  EVAL="results/eval_dpo_${TAG}.json"
  TRAJ="results/exp6_traj_${TAG}.json"

  echo "=== ${TAG}: train (beta=${B}) ===" | tee -a "$RUNLOG"
  $PY train_dpo.py \
    --train data/train.jsonl --output "$CKPT" \
    --beta "$B" --epochs 3 --lr 5e-6 --seed 42 \
    --log-history "$TRAJ" >> "$RUNLOG" 2>&1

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

  echo "=== ${TAG}: free checkpoint ===" | tee -a "$RUNLOG"
  rm -rf "$CKPT"
done
echo "ALLEXP6DONE" | tee -a "$RUNLOG"
