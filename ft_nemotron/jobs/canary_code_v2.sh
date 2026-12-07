#!/usr/bin/env bash
set -euo pipefail
MODEL="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
REV="a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
PIPE="/outputs/ft_nemotron/pipeline"

# Fail fast BEFORE booting vLLM (~2 min H200) if staged manifests/datasets are missing
PARA_SHA=$(python3 -c "import json; print(json.load(open('/outputs/ft_nemotron/data/canary_code_patch/MANIFEST.json'))['dataset_sha256'])")
OOD_SHA=$(python3 -c "import json; print(json.load(open('/outputs/ft_nemotron/data/ood_humanevalfix/MANIFEST.json'))['canary_sha256'])")
test -f /outputs/ft_nemotron/data/canary_code_patch/items.jsonl
test -f /outputs/ft_nemotron/data/ood_humanevalfix/items_canary.jsonl
echo "PINNED_SHAS: PARA=${PARA_SHA} OOD=${OOD_SHA}"

vllm serve "${MODEL}" \
  --revision "${REV}" \
  --served-model-name base \
  --tensor-parallel-size 1 \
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

rm -rf /tmp/canary_out_code_v2
mkdir -p /tmp/canary_out_code_v2
rc=0

python3 "${PIPE}/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model base \
  --data-dir /outputs/ft_nemotron/data/canary_code_patch --data-sha256 "${PARA_SHA}" \
  --temperature 0.0 --seeds 42 --max-tokens 8192 --out-dir /tmp/canary_out_code_v2/para_greedy || rc=$?

python3 "${PIPE}/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model base \
  --data-dir /outputs/ft_nemotron/data/canary_code_patch --data-sha256 "${PARA_SHA}" \
  --temperature 0.7 --seeds 42 --max-tokens 8192 --out-dir /tmp/canary_out_code_v2/para_sampled || rc=$?

python3 "${PIPE}/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model base \
  --data-dir /outputs/ft_nemotron/data/ood_humanevalfix --items-filename items_canary.jsonl --data-sha256 "${OOD_SHA}" \
  --temperature 0.0 --seeds 42 --max-tokens 8192 --out-dir /tmp/canary_out_code_v2/ood_greedy || rc=$?

python3 "${PIPE}/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model base \
  --data-dir /outputs/ft_nemotron/data/ood_humanevalfix --items-filename items_canary.jsonl --data-sha256 "${OOD_SHA}" \
  --temperature 0.7 --seeds 42 --max-tokens 8192 --out-dir /tmp/canary_out_code_v2/ood_sampled || rc=$?

if [ -n "$(ls -A /tmp/canary_out_code_v2 2>/dev/null)" ]; then
  python3 "${PIPE}/bucket_io.py" push-dir --local /tmp/canary_out_code_v2 --prefix canary_out_code_v2 --delete
fi
exit ${rc}
