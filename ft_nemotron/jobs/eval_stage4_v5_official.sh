#!/usr/bin/env bash
set -euo pipefail
PIPE="/outputs/ft_nemotron/pipeline"
BASE_MODEL="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
REV="a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
SEEN_DIR="/outputs/ft_nemotron/data/code_v3_splits/fresh_seen"
UNSEEN_DIR="/outputs/ft_nemotron/data/code_v3_splits/fresh_unseen"
OOD_DIR="/outputs/ft_nemotron/data/ood_humanevalfix"
SEEN_SHA=$(python3 -c "import json; print(json.load(open('${SEEN_DIR}/MANIFEST.json'))['dataset_sha256'])")
UNSEEN_SHA=$(python3 -c "import json; print(json.load(open('${UNSEEN_DIR}/MANIFEST.json'))['dataset_sha256'])")
OOD_SHA=$(python3 -c "import json; print(json.load(open('${OOD_DIR}/MANIFEST.json'))['dataset_sha256'])")

OUT="/tmp/eval_stage4_v5_out"
rm -rf /tmp/ckpt/stage4 "${OUT}"
mkdir -p "${OUT}"

VLLM_PID=""
push_progress() {
  if [ -d "${OUT}" ] && [ -n "$(ls -A "${OUT}" 2>/dev/null)" ]; then
    python3 "${PIPE}/bucket_io.py" push-dir --local "${OUT}" --prefix eval_stage4_v5_out
  fi
}

cleanup() {
  if [ -n "${VLLM_PID}" ]; then
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
  push_progress || true
}
trap cleanup EXIT

start_vllm() {
  local MODEL_NAME="$1" MAX_LEN="$2"; shift 2
  vllm serve "$@" --served-model-name "${MODEL_NAME}" --tensor-parallel-size 1 --max-model-len "${MAX_LEN}" \
    --mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3 --port 8000 > "/tmp/vllm_${MODEL_NAME}.log" 2>&1 &
  VLLM_PID=$!
  local READY=0
  for i in $(seq 1 360); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null; then READY=1; break; fi
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then tail -n 120 "/tmp/vllm_${MODEL_NAME}.log"; exit 1; fi
    sleep 2
  done
  if [ "${READY}" -ne 1 ]; then tail -n 120 "/tmp/vllm_${MODEL_NAME}.log"; exit 1; fi
}

stop_vllm() {
  if [ -n "${VLLM_PID}" ]; then
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
    VLLM_PID=""
    sleep 3
  fi
}

run_full_3suites() {
  local SERVED="$1" ARM_TAG="$2" MTOK="$3" WORKERS="$4" TIMEOUT="$5" EXTRA_FLAGS="$6" BASE_ARM="$7"
  for spec in \
    "fresh_seen:${SEEN_DIR}:items.jsonl:${SEEN_SHA}:42,137,2026:0.7" \
    "fresh_unseen:${UNSEEN_DIR}:items.jsonl:${UNSEEN_SHA}:42,137,2026:0.7" \
    "ood_humanevalfix:${OOD_DIR}:items.jsonl:${OOD_SHA}:42:0.0"; do
    IFS=: read -r TAG DDIR FN SHA SEEDS TEMP <<< "${spec}"
    local CMD=(python3 "${PIPE}/eval_model_cli.py"
      --base-url http://127.0.0.1:8000/v1 --model "${SERVED}"
      --data-dir "${DDIR}" --items-filename "${FN}" --data-sha256 "${SHA}"
      --seeds "${SEEDS}" --temperature "${TEMP}" --max-tokens "${MTOK}"
      --max-workers "${WORKERS}" --timeout "${TIMEOUT}"
      --out-dir "${OUT}/${ARM_TAG}/${TAG}")
    if [ "${EXTRA_FLAGS}" = "disable_thinking" ]; then
      CMD+=(--disable-thinking)
    fi
    if [ -n "${BASE_ARM}" ]; then
      CMD+=(--baseline-verdicts "${OUT}/${BASE_ARM}/${TAG}/verdicts.jsonl")
    fi
    echo "=== STAGE4 ARM=${ARM_TAG} SUITE=${TAG} MTOK=${MTOK} ==="
    "${CMD[@]}"
  done
  push_progress
}

# 1. BASE SERVER (max-model-len 20480): base@8k -> base_think_off@4k -> base_think_16k (seed 42)
start_vllm base 20480 "${BASE_MODEL}" --revision "${REV}"
run_full_3suites base base 8192 12 300 "" ""
run_full_3suites base base_think_off 4096 12 300 "disable_thinking" "base"

echo "=== STAGE4 ARM=base_think_16k SUITE=fresh_seen MTOK=16384 ==="
python3 "${PIPE}/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model base \
  --data-dir "${SEEN_DIR}" --items-filename items.jsonl --data-sha256 "${SEEN_SHA}" \
  --seeds 42 --temperature 0.7 --max-tokens 16384 --max-workers 8 --timeout 600 \
  --out-dir "${OUT}/base_think_16k/fresh_seen"

echo "=== STAGE4 ARM=base_think_16k SUITE=fresh_unseen MTOK=16384 ==="
python3 "${PIPE}/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model base \
  --data-dir "${UNSEEN_DIR}" --items-filename items.jsonl --data-sha256 "${UNSEEN_SHA}" \
  --seeds 42 --temperature 0.7 --max-tokens 16384 --max-workers 8 --timeout 600 \
  --out-dir "${OUT}/base_think_16k/fresh_unseen"
push_progress
stop_vllm

# 2. LOCKED CHAMPION: grpo_r2_v5_ep1 (runs/grpo_r2_v5_ep1, checkpoint-76)
rm -rf /tmp/ckpt/stage4
python3 "${PIPE}/bucket_io.py" pull-dir --prefix runs/grpo_r2_v5_ep1 --local /tmp/ckpt/stage4 --verify-checkpoint
start_vllm grpo_r2_v5_ep1 12288 /tmp/ckpt/stage4
run_full_3suites grpo_r2_v5_ep1 grpo_r2_v5_ep1 8192 12 300 "" "base"
stop_vllm
rm -rf /tmp/ckpt/stage4

# 3. STAGE-1 SFT ABLATION: sft1_v5 (runs/sft1_v5_code_v3)
python3 "${PIPE}/bucket_io.py" pull-dir --prefix runs/sft1_v5_code_v3 --local /tmp/ckpt/stage4 --verify-checkpoint
start_vllm sft1_v5 12288 /tmp/ckpt/stage4
run_full_3suites sft1_v5 sft1_v5 8192 12 300 "" "base"
stop_vllm
rm -rf /tmp/ckpt/stage4

echo "=== STAGE4_OFFICIAL_V5_ALL_COMPLETE ==="
