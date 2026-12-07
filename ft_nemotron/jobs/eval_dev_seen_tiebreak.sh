#!/usr/bin/env bash
set -euo pipefail
PIPE="/outputs/ft_nemotron/pipeline"
DEV_DIR="/outputs/ft_nemotron/data/code_v3_splits/dev_seen"
DEV_SHA=$(python3 -c "import json; print(json.load(open('${DEV_DIR}/MANIFEST.json'))['dataset_sha256'])")
rm -rf /tmp/ckpt/tiebreak /tmp/dev_seen_tiebreak_out
mkdir -p /tmp/dev_seen_tiebreak_out

VLLM_PID=""
cleanup() {
  if [ -n "${VLLM_PID}" ]; then
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

run_arm() {
  local NAME="$1" PREFIX="$2" BASE_VERDICTS="$3"
  rm -rf /tmp/ckpt/tiebreak
  python3 "${PIPE}/bucket_io.py" pull-dir --prefix "${PREFIX}" --local /tmp/ckpt/tiebreak --verify-checkpoint
  vllm serve /tmp/ckpt/tiebreak --served-model-name "${NAME}" --tensor-parallel-size 1 --max-model-len 12288 \
    --mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3 --port 8000 > "/tmp/vllm_${NAME}.log" 2>&1 &
  VLLM_PID=$!
  local READY=0
  for i in $(seq 1 300); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null; then READY=1; break; fi
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then tail -n 120 "/tmp/vllm_${NAME}.log"; exit 1; fi
    sleep 2
  done
  if [ "${READY}" -ne 1 ]; then tail -n 120 "/tmp/vllm_${NAME}.log"; exit 1; fi
  if [ -n "${BASE_VERDICTS}" ]; then
    python3 "${PIPE}/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model "${NAME}" \
      --data-dir "${DEV_DIR}" --items-filename items.jsonl --data-sha256 "${DEV_SHA}" \
      --temperature 0.7 --seeds 42,137,2026 --max-tokens 8192 --max-workers 12 --timeout 300 \
      --baseline-verdicts "${BASE_VERDICTS}" --out-dir "/tmp/dev_seen_tiebreak_out/${NAME}"
  else
    python3 "${PIPE}/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model "${NAME}" \
      --data-dir "${DEV_DIR}" --items-filename items.jsonl --data-sha256 "${DEV_SHA}" \
      --temperature 0.7 --seeds 42,137,2026 --max-tokens 8192 --max-workers 12 --timeout 300 \
      --out-dir "/tmp/dev_seen_tiebreak_out/${NAME}"
  fi
  kill "${VLLM_PID}" 2>/dev/null || true
  wait "${VLLM_PID}" 2>/dev/null || true
  VLLM_PID=""
  sleep 3
  rm -rf /tmp/ckpt/tiebreak
  python3 "${PIPE}/bucket_io.py" push-dir --local /tmp/dev_seen_tiebreak_out --prefix dev_seen_tiebreak_out
}

run_arm grpo_r2_v5_ep1 runs/grpo_r2_v5_ep1 ""
run_arm grpo_r2_v5 runs/grpo_r2_v5_code_v3 "/tmp/dev_seen_tiebreak_out/grpo_r2_v5_ep1/verdicts.jsonl"
