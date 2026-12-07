#!/usr/bin/env bash
# Zero-token public evaluation for Track ft-nemotron (Halo vllm-0.32.0-1.3.0, 1x H200).
# Usage: bash ft_nemotron/jobs/eval_public.sh <hf_model_id> [out_dir] [revision]
set -euo pipefail

MODEL_ID="${1:-RoosterCogburn77/nodehome-nemotron-3.5-lightning-code-patch-r2-ep1}"
OUT_DIR="${2:-/tmp/eval_out/ft_nemotron}"
MODEL_REV="${3:-}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIPE="${ROOT_DIR}/pipeline"

SEEN_DIR="${ROOT_DIR}/data/code_v3_splits/fresh_seen"
UNSEEN_DIR="${ROOT_DIR}/data/code_v3_splits/fresh_unseen"
OOD_DIR="${ROOT_DIR}/data/ood_humanevalfix"

SEEN_SHA="$(python3 -c "import json; print(json.load(open('${SEEN_DIR}/MANIFEST.json'))['dataset_sha256'])")"
UNSEEN_SHA="$(python3 -c "import json; print(json.load(open('${UNSEEN_DIR}/MANIFEST.json'))['dataset_sha256'])")"
OOD_SHA="$(python3 -c "import json; print(json.load(open('${OOD_DIR}/MANIFEST.json'))['dataset_sha256'])")"

mkdir -p "${OUT_DIR}"
VLLM_PID=""
cleanup() {
  if [ -n "${VLLM_PID}" ]; then
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

CMD=(vllm serve "${MODEL_ID}" --served-model-name eval_model --tensor-parallel-size 1
  --max-model-len 12288 --mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3 --port 8000)
if [ -n "${MODEL_REV}" ]; then CMD+=(--revision "${MODEL_REV}"); fi
"${CMD[@]}" > "${OUT_DIR}/vllm.log" 2>&1 &
VLLM_PID=$!

READY=0
for _ in $(seq 1 360); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null; then READY=1; break; fi
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then tail -n 120 "${OUT_DIR}/vllm.log"; exit 1; fi
  sleep 2
done
[ "${READY}" -eq 1 ] || { tail -n 120 "${OUT_DIR}/vllm.log"; exit 1; }

for spec in \
  "fresh_seen:${SEEN_DIR}:items.jsonl:${SEEN_SHA}:42,137,2026:0.7" \
  "fresh_unseen:${UNSEEN_DIR}:items.jsonl:${UNSEEN_SHA}:42,137,2026:0.7" \
  "ood_humanevalfix:${OOD_DIR}:items.jsonl:${OOD_SHA}:42:0.0"; do
  IFS=: read -r TAG DDIR FN SHA SEEDS TEMP <<< "${spec}"
  echo "=== PUBLIC_EVAL MODEL=${MODEL_ID} SUITE=${TAG} ==="
  python3 "${PIPE}/eval_model_cli.py" \
    --base-url http://127.0.0.1:8000/v1 --model eval_model \
    --data-dir "${DDIR}" --items-filename "${FN}" --data-sha256 "${SHA}" \
    --seeds "${SEEDS}" --temperature "${TEMP}" --max-tokens 8192 \
    --max-workers 12 --timeout 300 --out-dir "${OUT_DIR}/${TAG}"
done
echo "=== PUBLIC_EVAL_COMPLETE OUT=${OUT_DIR} ==="
