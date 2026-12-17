#!/usr/bin/env bash
# Reproduce the final NER model end to end (Linux). Run from the repo root:
#     bash reproduce.sh
#
# Needs a dataset at data/ner_dataset (see README: "Data"). Steps: create the uv environment, fine-tune
# jhu-clsp/mmBERT-small with the final recipe on all training rows, copy the EMA weights to model/,
# run eval_minimal.py on them.
# EPOCHS can be overridden for a quick smoke test (e.g. EPOCHS=0.01); the final model uses 7.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
[ -d data/ner_dataset ] || { echo "missing data/ner_dataset (see README: Data)"; exit 1; }
command -v uv >/dev/null || { echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }

uv sync

TAG="final-$(date +%Y%m%d-%H%M%S)"
uv run python train.py --full --max-length 512 --epochs "${EPOCHS:-7}" --lr 5e-5 --warmup-ratio 0.1 \
    --label-smoothing 0.1 --ema 0.99 --seed 42 --group-by-length --tag "$TAG"

RUN_DIR="$(ls -d mmbert-ner-output/*-"$TAG" | tail -1)"
mkdir -p model
cp "$RUN_DIR"/ema0.99/{config.json,model.safetensors,tokenizer.json,tokenizer_config.json} model/
echo "Final weights: model/ (copied from $RUN_DIR/ema0.99)"

# Sanity check (MODEL_DIR = "model"). Trained on the validation rows too, so this score is optimistic (see REPORT.md).
uv run python eval_minimal.py
