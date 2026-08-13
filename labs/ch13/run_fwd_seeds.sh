#!/usr/bin/env bash
# Forward DPO (lr=5e-6, beta=0.1, 3 epochs) cross-seed sweep.
# Original headline run = seed 42 (eval_dpo_lr5e6.json). This adds seeds 1,2,3.
# Pattern: train -> eval on held-out -> compare vs SFT -> delete checkpoint (free disk).
set -e
cd /workspace/labs/ch13
PY=/venv/main/bin/python
RUNLOG=results/fwd_seeds.runlog
: > "$RUNLOG"

for S in 1 2 3; do
  echo "=== SEED $S: train ===" | tee -a "$RUNLOG"
  CKPT="checkpoints/dpo_lr5e6_s${S}"
  $PY train_dpo.py \
    --train data/train.jsonl \
    --output "$CKPT" \
    --beta 0.1 --epochs 3 --lr 5e-6 \
    --seed "$S" >> "$RUNLOG" 2>&1

  echo "=== SEED $S: eval ===" | tee -a "$RUNLOG"
  $PY eval_sentiment.py \
    --model "$CKPT" \
    --label "dpo_lr5e6_s${S}" \
    --out "results/eval_dpo_lr5e6_s${S}.json" >> "$RUNLOG" 2>&1

  echo "=== SEED $S: compare vs SFT ===" | tee -a "$RUNLOG"
  $PY eval_sentiment.py \
    --compare results/eval_sft.json "results/eval_dpo_lr5e6_s${S}.json" \
    > "results/compare_fwd_s${S}.txt" 2>> "$RUNLOG"
  cat "results/compare_fwd_s${S}.txt" | tee -a "$RUNLOG"

  echo "=== SEED $S: free checkpoint ===" | tee -a "$RUNLOG"
  rm -rf "$CKPT"
done
echo "ALLFWDSEEDSDONE" | tee -a "$RUNLOG"
