#!/usr/bin/env bash
# Lab 13 Exp4: label-noise robustness sweep.
# Two mechanisms (flip = adversarial, random = symmetric) x ratios {0.1,0.25,0.4,0.5}.
# Working config = forward headline: lr=5e-6, beta=0.1, 3 epochs, seed=42.
# The clean point (ratio 0.0) reuses results/eval_dpo_lr5e6.json (not retrained here).
# Pattern per point: make noisy data -> train -> eval held-out -> compare vs SFT -> delete ckpt.
set -e
cd /workspace/labs/ch13
PY=/venv/main/bin/python
RUNLOG=results/exp4_noise.runlog
: > "$RUNLOG"

for T in flip random; do
  for R in 0.1 0.25 0.4 0.5; do
    TAG="${T}_${R}"
    DATA="data/train_noise_${TAG}.jsonl"
    CKPT="checkpoints/dpo_noise_${TAG}"
    EVAL="results/eval_noise_${TAG}.json"

    echo "=== ${TAG}: make noisy ===" | tee -a "$RUNLOG"
    $PY make_noisy_dataset.py --noise-type "$T" --ratio "$R" --seed 42 \
      --out "$DATA" >> "$RUNLOG" 2>&1

    echo "=== ${TAG}: train ===" | tee -a "$RUNLOG"
    $PY train_dpo.py \
      --train "$DATA" --output "$CKPT" \
      --beta 0.1 --epochs 3 --lr 5e-6 --seed 42 >> "$RUNLOG" 2>&1

    echo "=== ${TAG}: eval held-out ===" | tee -a "$RUNLOG"
    $PY eval_sentiment.py \
      --model "$CKPT" --label "noise_${TAG}" \
      --out "$EVAL" >> "$RUNLOG" 2>&1

    echo "=== ${TAG}: compare vs SFT ===" | tee -a "$RUNLOG"
    $PY eval_sentiment.py \
      --compare results/eval_sft.json "$EVAL" \
      > "results/compare_noise_${TAG}.txt" 2>> "$RUNLOG"
    cat "results/compare_noise_${TAG}.txt" | tee -a "$RUNLOG"

    echo "=== ${TAG}: free checkpoint ===" | tee -a "$RUNLOG"
    rm -rf "$CKPT"
  done
done
echo "ALLEXP4DONE" | tee -a "$RUNLOG"
