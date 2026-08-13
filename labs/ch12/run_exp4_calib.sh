#!/usr/bin/env bash
# Lab 12 Exp4 CALIBRATION -- single full-SFT arm under the denser paraphrase
#   recipe (13 records/fact). Goal: confirm held-out recall lands near ~40%
#   before committing to the full 6-arm sweep. Same eval/scorer as run_exp4.sh,
#   nothing relaxed: held-out phrasing, novel answers, token-substring scoring.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-/workspace/.venv/bin/python}"
EPOCHS="${EPOCHS:-10}"
BASE="Qwen/Qwen2.5-3B"
mkdir -p answers/logs results checkpoints

echo "[calib] generating synthetic facts (dense recipe) ..."
"$PY" gen_synth_facts.py --n-entities 60 --seed 0

DATA=data/synth_train.jsonl

echo "[calib] base control (no train) ..."
"$PY" exp4_inject_eval.py --model "$BASE" \
    --label base --out answers/logs/gen_inject_base.jsonl

echo "[calib] train full_sft_inject ($EPOCHS ep) ..."
"$PY" train_full_sft.py --data "$DATA" \
    --out-dir checkpoints/inject_full_sft --epochs "$EPOCHS"
"$PY" exp4_inject_eval.py --model checkpoints/inject_full_sft \
    --label full_sft --out answers/logs/gen_inject_full_sft.jsonl

echo "[calib] scoring base + full_sft ..."
"$PY" exp4_inject_eval.py \
    --eval-jsonl answers/logs/gen_inject_base.jsonl \
    --eval-jsonl answers/logs/gen_inject_full_sft.jsonl \
    --report answers/exp4_calib.md --json-out results/exp4_calib.json

echo "CALIBDONE"
