#!/usr/bin/env bash
set -euo pipefail
PIPE="/outputs/ft_nemotron/pipeline"
BASE_MODEL="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
REV="a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
SUB_PREFIX="${SUBMISSION_CKPT_PREFIX:-runs/stage3_arm_b_v3}"
SEEN_SHA=$(python3 -c "import json; print(json.load(open('/outputs/ft_nemotron/data/code_v3_splits/fresh_seen/MANIFEST.json'))['dataset_sha256'])")
UNSEEN_SHA=$(python3 -c "import json; print(json.load(open('/outputs/ft_nemotron/data/code_v3_splits/fresh_unseen/MANIFEST.json'))['dataset_sha256'])")
OOD_SHA=$(python3 -c "import json; print(json.load(open('/outputs/ft_nemotron/data/ood_humanevalfix/MANIFEST.json'))['probe_sha256'])")
rm -rf /tmp/ckpt/sub /tmp/eval_stage4_out
mkdir -p /tmp/eval_stage4_out
python3 "${PIPE}/bucket_io.py" pull-dir --prefix "${SUB_PREFIX}" --local /tmp/ckpt/sub --verify-checkpoint
run_arm() {
  local NAME="$1" BDIR="$2"; shift 2
  vllm serve "$@" --served-model-name "${NAME}" --tensor-parallel-size 1 --max-model-len 12288 \
    --mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3 --port 8000 > "/tmp/vllm_${NAME}.log" 2>&1 &
  local PID=$! READY=0
  for i in $(seq 1 300); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null; then READY=1; break; fi
    if ! kill -0 ${PID} 2>/dev/null; then cat "/tmp/vllm_${NAME}.log"; exit 1; fi
    sleep 2
  done
  if [ "${READY}" -ne 1 ]; then tail -n 120 "/tmp/vllm_${NAME}.log"; kill "${PID}" 2>/dev/null || true; exit 1; fi
  for tup in \
    "fresh_seen:/outputs/ft_nemotron/data/code_v3_splits/fresh_seen:items.jsonl:${SEEN_SHA}:42,137,2026:0.7:8192" \
    "fresh_unseen:/outputs/ft_nemotron/data/code_v3_splits/fresh_unseen:items.jsonl:${UNSEEN_SHA}:42,137,2026:0.7:8192" \
    "ood_humanevalfix:/outputs/ft_nemotron/data/ood_humanevalfix:items_probe.jsonl:${OOD_SHA}:42:0.0:4096"; do
    IFS=: read -r TAG DDIR FN SHA SEEDS TEMP MTOK <<< "${tup}"
    local EXTRA=()
    if [ -n "${BDIR}" ]; then EXTRA=(--baseline-verdicts "${BDIR}/${TAG}/verdicts.jsonl"); fi
    python3 "${PIPE}/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model "${NAME}" \
      --data-dir "${DDIR}" --items-filename "${FN}" --data-sha256 "${SHA}" \
      --seeds "${SEEDS}" --temperature "${TEMP}" --max-tokens "${MTOK}" --max-workers 8 --timeout 300 \
      "${EXTRA[@]}" --out-dir "/tmp/eval_stage4_out/${NAME}/${TAG}"
  done
  kill "${PID}" 2>/dev/null || true
  wait "${PID}" 2>/dev/null || true
}
run_arm base "" "${BASE_MODEL}" --revision "${REV}"
run_arm submission "/tmp/eval_stage4_out/base" /tmp/ckpt/sub
python3 "${PIPE}/bucket_io.py" push-dir --local /tmp/eval_stage4_out --prefix eval_stage4_out --delete
