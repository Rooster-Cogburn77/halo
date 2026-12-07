#!/usr/bin/env bash
# Reproduce ft-nemotron evaluation from a clean checkout on the public Halo vLLM image.
set -euo pipefail
MODEL="${1:?Usage: bash ft_nemotron/reproduce.sh <hf-model-id> <eval-data-dir-or-url> <data-sha256> <out-dir>}"
DATA="${2:?}"
SHA="${3:?}"
OUT="${4:?}"

vllm serve "${MODEL}" \
  --served-model-name target \
  --tensor-parallel-size 1 \
  --mamba-ssm-cache-dtype float32 \
  --reasoning-parser nemotron_v3 \
  --port 8000 > /tmp/vllm_reproduce.log 2>&1 &
PID=$!
trap 'kill ${PID} 2>/dev/null || true' EXIT

for i in $(seq 1 180); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null; then break; fi
  sleep 2
done
curl -sf http://127.0.0.1:8000/health

python3 ft_nemotron/pipeline/eval_model_cli.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model target \
  --data-dir "${DATA}" \
  --data-sha256 "${SHA}" \
  --seeds 42,137,2026 \
  --temperature 0.7 \
  --max-tokens 4096 \
  --out-dir "${OUT}"
