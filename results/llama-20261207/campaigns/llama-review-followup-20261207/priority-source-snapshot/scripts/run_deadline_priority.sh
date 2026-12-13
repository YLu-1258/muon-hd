#!/usr/bin/env bash
set -euo pipefail
cd .
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=.cache/huggingface
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export MUON_DATA_CACHE=.cache/encoded-data
exec .venv/bin/python -u -m experiments.llama.deadline \
  --model Llama-3.2-checkpoints/Llama-3.2-1B \
  --previous runs/llama-reproduction-20261206-experiments \
  --output runs/llama-review-followup-20261207 \
  --cosine-output runs/llama-review-cosine-transfer-20261207 \
  --gpus 0 1 6 7 8 9 2 3 4 5
