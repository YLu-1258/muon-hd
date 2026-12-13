#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MUON_DATA_CACHE="${MUON_DATA_CACHE:-$PWD/.cache/encoded-data}"
exec "${PYTHON:-python}" -u -m experiments.llama.deadline \
  --model "${MUON_MODEL:-$PWD/Llama-3.2-checkpoints/Llama-3.2-1B}" \
  --previous runs/llama-reproduction-20261206-experiments \
  --output runs/llama-review-followup-20261207 \
  --cosine-output runs/llama-review-cosine-transfer-20261207 \
  --gpus "${@:-0}"
