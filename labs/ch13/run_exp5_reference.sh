#!/usr/bin/env bash
# Lab 13 Exp5: reference-model sensitivity.
# Two reference settings, policy init FIXED = masked SFT in both, everything else
# frozen (same data/train.jsonl, beta=0.1, lr=5e-6, 3 epochs, seed=42):
#   leg A: reference = ch11/checkpoints/sft         -> REUSES headline dpo_lr5e6
#          (sentiment eval_dpo_lr5e6.json, Lab11 gate 0.892, Exp3 implicit reward)
#   leg B: reference = ch11/checkpoints/sft_nomask  -> trained fresh here
# Only the frozen reference changes; this isolates the reference-model effect.
# Per (new) leg: train -> held-out sentiment eval -> compare vs SFT ->
#   Lab11 format/leak gate -> implicit reward (vs its OWN training reference) ->
#   delete checkpoint (disk-safe; all checkpoint-needing steps run first).
set -e
cd /workspace/labs/ch13
PY=/venv/main/bin/python
SFT=/workspace/labs/ch11/checkpoints/sft
NOMASK=/workspace/labs/ch11/checkpoints/sft_nomask
RUNLOG=results/exp5_reference.runlog
: > "$RUNLOG"

TAG="refnomask"
CKPT="checkpoints/dpo_${TAG}"
EVAL="results/eval_dpo_${TAG}.json"

echo "=== ${TAG}: train (policy=sft, reference=sft_nomask) ===" | tee -a "$RUNLOG"
$PY train_dpo.py \
  --train data/train.jsonl --output "$CKPT" \
  --policy "$SFT" --reference "$NOMASK" \
  --beta 0.1 --epochs 3 --lr 5e-6 --seed 42 >> "$RUNLOG" 2>&1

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

echo "=== ${TAG}: implicit reward (ref=sft_nomask, its training reference) ===" | tee -a "$RUNLOG"
$PY exp3_implicit_reward.py \
  --ref "$NOMASK" --policy "$CKPT" \
  --data data/heldout.jsonl --beta 0.1 \
  --out "results/exp3_implicit_reward_${TAG}.json" >> "$RUNLOG" 2>&1

echo "=== ${TAG}: free checkpoint ===" | tee -a "$RUNLOG"
rm -rf "$CKPT"
echo "ALLEXP5DONE" | tee -a "$RUNLOG"
