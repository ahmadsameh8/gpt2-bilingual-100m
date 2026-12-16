#!/bin/bash
# The whole pipeline, from raw text to the final 100M model. Apple silicon only.
set -euo pipefail
cd "$(dirname "$0")"

# Fail now, not after a day of pretraining, if the examples are missing.
for stage in sft chat refine focus; do
    for split in train validation; do
        [[ -f "data/$stage/$split.jsonl" ]] || { echo "Missing data/$stage/$split.jsonl (see README)"; exit 1; }
    done
done

python prepare_data.py
for stage in pretrain grow sft chat refine focus; do
    python train.py "$stage"
done

python export.py runs/grow.safetensors   models/gpt2-100m-base
python export.py runs/sft.safetensors    models/gpt2-100m-sft
python export.py runs/chat.safetensors   models/gpt2-100m-chat
python export.py runs/focus.safetensors  models/gpt2-100m-chat-refined
