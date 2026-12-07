#!/usr/bin/env bash
set -euo pipefail
PIPE="/outputs/ft_nemotron/pipeline"
CKPT_PREFIX="${SFT_CKPT_PREFIX:-runs/sft1_code_v3}"
test -f /outputs/ft_nemotron/data/code_v3_splits/bon_prompts/items.jsonl
rm -rf /tmp/ckpt/sft1 /tmp/bon_stage2
python3 "${PIPE}/bucket_io.py" pull-dir --prefix "${CKPT_PREFIX}" --local /tmp/ckpt/sft1 --verify-checkpoint
vllm serve /tmp/ckpt/sft1 --served-model-name sft1 --tensor-parallel-size 1 --max-model-len 8192 \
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
python3 "${PIPE}/bon_sample.py" --base-url http://127.0.0.1:8000/v1 --model sft1 \
  --items /outputs/ft_nemotron/data/code_v3_splits/bon_prompts/items.jsonl \
  --n-samples 8 --temperature 0.8 --max-tokens 4096 --max-workers 8 --timeout 300 \
  --out-dir /tmp/bon_stage2
python3 "${PIPE}/bucket_io.py" push-dir --local /tmp/bon_stage2 --prefix ft_nemotron/data/bon_stage2 --delete
