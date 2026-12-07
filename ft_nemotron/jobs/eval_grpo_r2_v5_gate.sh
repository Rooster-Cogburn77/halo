#!/usr/bin/env bash
set -euo pipefail
PIPE="/outputs/ft_nemotron/pipeline"
CKPT_PREFIX="${GRPO_CKPT_PREFIX:-runs/grpo_r2_v5_code_v3}"
OUT_PREFIX="${GRPO_GATE_OUT_PREFIX:-grpo_r2_v5_gate_out}"
MODEL_NAME="${GRPO_MODEL_NAME:-grpo_r2_v5}"
SEEN_SHA=$(python3 -c "import json; print(json.load(open('/outputs/ft_nemotron/data/canary_code_patch/MANIFEST.json'))['dataset_sha256'])")
UNSEEN_SHA=$(python3 -c "import json; print(json.load(open('/outputs/ft_nemotron/data/canary_unseen/MANIFEST.json'))['dataset_sha256'])")
OOD_SHA=$(python3 -c "import json; print(json.load(open('/outputs/ft_nemotron/data/ood_humanevalfix/MANIFEST.json'))['probe_sha256'])")
rm -rf /tmp/ckpt/grpo_r2_eval /tmp/grpo_r2_gate_out
mkdir -p /tmp/grpo_r2_gate_out
python3 "${PIPE}/bucket_io.py" pull-dir --prefix "${CKPT_PREFIX}" --local /tmp/ckpt/grpo_r2_eval --verify-checkpoint
vllm serve /tmp/ckpt/grpo_r2_eval --served-model-name "${MODEL_NAME}" --tensor-parallel-size 1 --max-model-len 12288 \
  --mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3 --port 8000 > /tmp/vllm.log 2>&1 &
VLLM_PID=$!
trap 'kill ${VLLM_PID} 2>/dev/null || true' EXIT
READY=0
for i in $(seq 1 300); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null; then READY=1; break; fi
  if ! kill -0 ${VLLM_PID} 2>/dev/null; then cat /tmp/vllm.log; exit 1; fi
  sleep 2
done
if [ "${READY}" -ne 1 ]; then tail -n 120 /tmp/vllm.log; exit 1; fi
rc=0
python3 "${PIPE}/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model "${MODEL_NAME}" \
  --data-dir /outputs/ft_nemotron/data/canary_code_patch --data-sha256 "${SEEN_SHA}" \
  --temperature 0.7 --seeds 42,137 --max-tokens 8192 --max-workers 8 --timeout 300 \
  --out-dir /tmp/grpo_r2_gate_out/seen_sampled || rc=$?
python3 "${PIPE}/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model "${MODEL_NAME}" \
  --data-dir /outputs/ft_nemotron/data/canary_unseen --data-sha256 "${UNSEEN_SHA}" \
  --temperature 0.7 --seeds 42,137 --max-tokens 8192 --max-workers 8 --timeout 300 \
  --out-dir /tmp/grpo_r2_gate_out/unseen_sampled || rc=$?
python3 "${PIPE}/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model "${MODEL_NAME}" \
  --data-dir /outputs/ft_nemotron/data/ood_humanevalfix --items-filename items_probe.jsonl --data-sha256 "${OOD_SHA}" \
  --temperature 0.0 --seeds 42 --max-tokens 8192 --max-workers 8 --timeout 300 \
  --out-dir /tmp/grpo_r2_gate_out/ood_humanevalfix_greedy || rc=$?
if [ -n "$(ls -A /tmp/grpo_r2_gate_out 2>/dev/null)" ]; then
  python3 "${PIPE}/bucket_io.py" push-dir --local /tmp/grpo_r2_gate_out --prefix "${OUT_PREFIX}" --delete
fi
exit ${rc}
