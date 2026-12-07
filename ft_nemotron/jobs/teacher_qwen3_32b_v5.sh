#!/usr/bin/env bash
set -euo pipefail
PIPE="/outputs/ft_nemotron/pipeline"
ITEMS="/outputs/ft_nemotron/data/code_v3_splits/train_sft1/items_720_v4.jsonl"
MANIFEST="/outputs/ft_nemotron/data/code_v3_splits/train_sft1/MANIFEST_V4.json"
OUT_DIR="/tmp/teacher_qwen3_32b_v5"
TARGET_PREFIX="${TEACHER_TARGET_PREFIX:-runs/teacher_qwen3_32b_v5}"

test -f "${ITEMS}"
test -f "${MANIFEST}"
ITEMS_SHA=$(python3 -c "import json; print(json.load(open('${MANIFEST}'))['items_720_v4_jsonl_sha256'])")
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

echo "[preflight] verifying vLLM qwen3 reasoning parser support..."
python3 - <<'PY'
from vllm.reasoning import ReasoningParserManager
registered = sorted(ReasoningParserManager.list_registered())
print("REGISTERED_REASONING_PARSERS:", registered, flush=True)
if "qwen3" not in registered:
    raise SystemExit("ERROR: qwen3 reasoning parser not registered in vLLM")
PY

rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"

vllm serve Qwen/Qwen3-32B \
  --served-model-name qwen3-32b \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --max-model-len 12288 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --reasoning-parser qwen3 \
  --port 8000 > /tmp/vllm_teacher.log 2>&1 &
VLLM_PID=$!
trap 'kill ${VLLM_PID} 2>/dev/null || true' EXIT

READY=0
for i in $(seq 1 300); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null; then READY=1; break; fi
  if ! kill -0 ${VLLM_PID} 2>/dev/null; then tail -n 120 /tmp/vllm_teacher.log; exit 1; fi
  sleep 2
done
if [ "${READY}" -ne 1 ]; then tail -n 120 /tmp/vllm_teacher.log; exit 1; fi

COMMON_ARGS=(
  --base-url http://127.0.0.1:8000/v1
  --model qwen3-32b
  --teacher-label Qwen/Qwen3-32B
  --items "${ITEMS}"
  --items-sha256 "${ITEMS_SHA}"
  --out-dir "${OUT_DIR}"
  --pregate-min-overall "${PREGATE_MIN_OVERALL:-0.50}"
  --pregate-min-band "${PREGATE_MIN_BAND:-0.25}"
  --pregate-max-trunc "${PREGATE_MAX_TRUNC:-0.35}"
  --n-samples "${TEACHER_N_SAMPLES:-4}"
  --temperature 0.6
  --top-p 0.95
  --top-k 20
  --b12-max-tokens "${TEACHER_B12_MAX_TOKENS:-4096}"
  --b3-max-tokens "${TEACHER_B3_MAX_TOKENS:-5120}"
  --b12-max-reasoning-tokens "${TEACHER_B12_MAX_REASONING:-2400}"
  --b3-max-reasoning-tokens "${TEACHER_B3_MAX_REASONING:-2800}"
  --max-workers "${TEACHER_MAX_WORKERS:-32}"
  --timeout 300
)

# Phase 1: 18-item stratified pre-gate (push immediately on pass OR fail-fast for live observability)
rc=0
python3 "${PIPE}/teacher_trace_gen.py" "${COMMON_ARGS[@]}" --mode pregate || rc=$?
if [ -n "$(ls -A "${OUT_DIR}" 2>/dev/null)" ]; then
  python3 "${PIPE}/bucket_io.py" push-dir --local "${OUT_DIR}" --prefix "${TARGET_PREFIX}" --delete
fi
if [ "${rc}" -ne 0 ] || [ "${TEACHER_MODE:-full}" = "pregate" ]; then
  exit ${rc}
fi

# Phase 2: remaining 612 items (resume skips the 72 completed pre-gate rollouts)
rc=0
python3 "${PIPE}/teacher_trace_gen.py" "${COMMON_ARGS[@]}" --mode full --resume || rc=$?
if [ -n "$(ls -A "${OUT_DIR}" 2>/dev/null)" ]; then
  python3 "${PIPE}/bucket_io.py" push-dir --local "${OUT_DIR}" --prefix "${TARGET_PREFIX}" --delete
fi
exit ${rc}
