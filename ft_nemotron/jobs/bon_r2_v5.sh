#!/usr/bin/env bash
set -euo pipefail
PIPE="/outputs/ft_nemotron/pipeline"
CKPT_PREFIX="${GRPO_CKPT_PREFIX:-runs/grpo_bin163_v5_code_v3}"
OUT_PREFIX="${BON_OUT_PREFIX:-bon_r2_v5_out}"
ITEMS="/outputs/ft_nemotron/data/code_v3_splits/bon_prompts/items.jsonl"
EXPECTED_SHA="f85bdb1ceb62092db59b398a497417821a7119790a6d0492277326feca0627f2"
ACTUAL_SHA=$(sha256sum "${ITEMS}" | awk '{print $1}')
if [ "${ACTUAL_SHA}" != "${EXPECTED_SHA}" ]; then
  echo "ERROR: bon_prompts SHA mismatch: ${ACTUAL_SHA} != ${EXPECTED_SHA}" >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
rm -rf /tmp/ckpt/grpo_bin163_v5 /tmp/bon_r2_v5
mkdir -p /tmp/bon_r2_v5
python3 "${PIPE}/bucket_io.py" pull-dir --prefix "${CKPT_PREFIX}" --local /tmp/ckpt/grpo_bin163_v5 --verify-checkpoint
vllm serve /tmp/ckpt/grpo_bin163_v5 --served-model-name grpo_bin163_v5 --tensor-parallel-size 1 --max-model-len 8192 \
  --mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3 --port 8000 > /tmp/vllm.log 2>&1 &
VLLM_PID=$!
PUSHED_FINAL=0
cleanup() {
  kill ${VLLM_PID} 2>/dev/null || true
  if [ "${PUSHED_FINAL}" -ne 1 ] && [ -s /tmp/bon_r2_v5/bon_all_samples.jsonl ]; then
    echo "WARN: pushing partial /tmp/bon_r2_v5 on early exit"
    python3 "${PIPE}/bucket_io.py" push-dir --local /tmp/bon_r2_v5 --prefix "${OUT_PREFIX}" || true
  fi
}
trap cleanup EXIT
READY=0
for i in $(seq 1 300); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null; then READY=1; break; fi
  if ! kill -0 ${VLLM_PID} 2>/dev/null; then cat /tmp/vllm.log; exit 1; fi
  sleep 2
done
if [ "${READY}" -ne 1 ]; then tail -n 120 /tmp/vllm.log; exit 1; fi
python3 "${PIPE}/bon_sample.py" --base-url http://127.0.0.1:8000/v1 --model grpo_bin163_v5 \
  --items "${ITEMS}" \
  --n-samples 8 --temperature 0.8 --max-tokens 5120 --max-workers 24 --timeout 300 \
  --partial-credit-cap 0.0 --min-reward-spread 0.5 \
  --max-loop-negatives-per-group 2 --min-loop-tokens 4609 \
  --out-dir /tmp/bon_r2_v5
python3 "${PIPE}/bucket_io.py" push-dir --local /tmp/bon_r2_v5 --prefix "${OUT_PREFIX}" --delete
PUSHED_FINAL=1
