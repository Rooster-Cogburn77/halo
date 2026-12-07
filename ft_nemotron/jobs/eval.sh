#!/usr/bin/env bash
set -euo pipefail
PIPE="/outputs/ft_nemotron/pipeline"
BASE_MODEL="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
REV="a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
SUB_PREFIX="${SUBMISSION_CKPT_PREFIX:-runs/final_merged}"
EVAL_SHA=$(python3 -c "import json; print(json.load(open('/outputs/ft_nemotron/data/eval_bundle/MANIFEST.json'))['dataset_sha256'])")
test -f /outputs/ft_nemotron/data/eval_bundle/items.jsonl

rm -rf /tmp/ckpt/submission /tmp/eval_out
python3 "${PIPE}/bucket_io.py" pull-dir \
  --prefix "${SUB_PREFIX}" \
  --local /tmp/ckpt/submission \
  --verify-checkpoint

run_arm() {
  local NAME="$1"; shift
  local BASE_VERDICTS="$1"; shift
  vllm serve "$@" --served-model-name "${NAME}" --tensor-parallel-size 1 \
    --mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3 --port 8000 > "/tmp/vllm_${NAME}.log" 2>&1 &
  local PID=$!
  local READY=0
  for i in $(seq 1 300); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null; then READY=1; break; fi
    if ! kill -0 ${PID} 2>/dev/null; then cat "/tmp/vllm_${NAME}.log"; exit 1; fi
    sleep 2
  done
  if [ "${READY}" -ne 1 ]; then tail -n 120 "/tmp/vllm_${NAME}.log"; kill "${PID}" 2>/dev/null || true; exit 1; fi
  local EXTRA=()
  if [ -n "${BASE_VERDICTS}" ]; then EXTRA=(--baseline-verdicts "${BASE_VERDICTS}"); fi
  python3 "${PIPE}/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model "${NAME}" \
    --data-dir /outputs/ft_nemotron/data/eval_bundle --data-sha256 "${EVAL_SHA}" --seeds 42,137,2026 --temperature 0.7 --max-tokens 6144 \
    "${EXTRA[@]}" --out-dir "/tmp/eval_out/${NAME}_sampled"
  kill "${PID}" 2>/dev/null || true
  wait "${PID}" 2>/dev/null || true
}

run_arm base "" "${BASE_MODEL}" --revision "${REV}"
run_arm submission "/tmp/eval_out/base_sampled/verdicts.jsonl" /tmp/ckpt/submission

python3 "${PIPE}/bucket_io.py" push-dir --local /tmp/eval_out --prefix eval_out --delete
