#!/usr/bin/env bash
set -euo pipefail
MODEL="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
REV="a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
PIPE="/outputs/ft_nemotron/pipeline"

SEEN_SHA=$(python3 -c "import json; print(json.load(open('/outputs/ft_nemotron/data/canary_code_patch/MANIFEST.json'))['dataset_sha256'])")
UNSEEN_SHA=$(python3 -c "import json; print(json.load(open('/outputs/ft_nemotron/data/canary_unseen/MANIFEST.json'))['dataset_sha256'])")
test -f /outputs/ft_nemotron/data/canary_code_patch/items.jsonl
test -f /outputs/ft_nemotron/data/canary_unseen/items.jsonl
echo "PINNED_SHAS: SEEN=${SEEN_SHA} UNSEEN=${UNSEEN_SHA}"

vllm serve "${MODEL}" \
  --revision "${REV}" \
  --served-model-name base \
  --tensor-parallel-size 1 \
  --max-model-len 20480 \
  --mamba-ssm-cache-dtype float32 \
  --reasoning-parser nemotron_v3 \
  --port 8000 > /tmp/vllm_probe.log 2>&1 &
VLLM_PID=$!
trap 'kill ${VLLM_PID} 2>/dev/null || true' EXIT

READY=0
for i in $(seq 1 300); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null; then READY=1; break; fi
  if ! kill -0 ${VLLM_PID} 2>/dev/null; then cat /tmp/vllm_probe.log; exit 1; fi
  sleep 2
done
if [ "${READY}" -ne 1 ]; then tail -n 120 /tmp/vllm_probe.log; exit 1; fi

rm -rf /tmp/canary_out_code_v3_16k
mkdir -p /tmp/canary_out_code_v3_16k
rc=0

python3 "${PIPE}/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model base \
  --data-dir /outputs/ft_nemotron/data/canary_code_patch --data-sha256 "${SEEN_SHA}" \
  --temperature 0.7 --seeds 42 --max-tokens 16384 --max-workers 8 --timeout 600 \
  --out-dir /tmp/canary_out_code_v3_16k/seen_16k_sampled || rc=$?

python3 "${PIPE}/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model base \
  --data-dir /outputs/ft_nemotron/data/canary_unseen --data-sha256 "${UNSEEN_SHA}" \
  --temperature 0.7 --seeds 42 --max-tokens 16384 --max-workers 8 --timeout 600 \
  --out-dir /tmp/canary_out_code_v3_16k/unseen_16k_sampled || rc=$?

python3 "${PIPE}/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model base \
  --data-dir /outputs/ft_nemotron/data/canary_code_patch --data-sha256 "${SEEN_SHA}" \
  --temperature 0.7 --seeds 42 --max-tokens 4096 --max-workers 8 --timeout 300 --disable-thinking \
  --out-dir /tmp/canary_out_code_v3_16k/seen_nothink_sampled || rc=$?

python3 "${PIPE}/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model base \
  --data-dir /outputs/ft_nemotron/data/canary_unseen --data-sha256 "${UNSEEN_SHA}" \
  --temperature 0.7 --seeds 42 --max-tokens 4096 --max-workers 8 --timeout 300 --disable-thinking \
  --out-dir /tmp/canary_out_code_v3_16k/unseen_nothink_sampled || rc=$?

if [ -n "$(ls -A /tmp/canary_out_code_v3_16k 2>/dev/null)" ]; then
  python3 "${PIPE}/bucket_io.py" push-dir --local /tmp/canary_out_code_v3_16k --prefix canary_out_code_v3_16k --delete
fi
exit ${rc}
