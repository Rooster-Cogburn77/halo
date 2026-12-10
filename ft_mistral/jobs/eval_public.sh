#!/usr/bin/env bash
# Docker-wrapped vLLM 0.32.0 evaluation runner with fail-loud readiness diagnostics.
set -euo pipefail
M="${1:?model}"
IT="${2:?items}"
SHA="${3:?sha}"
OD="${4:-/tmp/ft_mistral_repro/eval}"
SUITE="${5:-grounding}"
REV="${6:-}"
COMPARE_BASE="${7:-}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_ROOT="${OUT_ROOT:-/tmp/ft_mistral_repro}"
DATA_DIR="${DATA_DIR:-/tmp/ft_mistral_public_data}"
VLLM_IMAGE="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}"
PORT="${PORT:-8000}"
WAIT_ITERS="${VLLM_WAIT_ITERS:-120}"
SRV="ft-mistral-vllm-$$"

mkdir -p "${OD}" "${OUT_ROOT}/hf"
trap 'docker rm -f "${SRV}" >/dev/null 2>&1 || true' EXIT INT TERM

REV_ARGS=()
if [ -n "${REV}" ]; then
  REV_ARGS=(--revision "${REV}")
fi

docker run -d --name "${SRV}" --gpus all --network=host --ipc=host \
  -e HF_HOME=/tmp/ft_mistral_repro/hf \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  -v "${OUT_ROOT}":/tmp/ft_mistral_repro \
  -v "${DATA_DIR}":/tmp/ft_mistral_public_data:ro \
  "${VLLM_IMAGE}" "${M}" "${REV_ARGS[@]}" \
  --served-model-name eval_model --tensor-parallel-size 1 --max-model-len 8192 --port "${PORT}"

READY=0
for _ in $(seq 1 "${WAIT_ITERS}"); do
  if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then
    READY=1
    break
  fi
  if ! docker ps -q --filter "name=^/${SRV}$" | grep -q .; then
    echo "FATAL: vLLM container ${SRV} exited prematurely for ${M}" >&2
    docker logs --tail 200 "${SRV}" >&2 || true
    exit 21
  fi
  sleep 5
done
if [ "${READY}" -ne 1 ]; then
  echo "FATAL: vLLM readiness timed out after $((WAIT_ITERS * 5))s for ${M}" >&2
  docker logs --tail 200 "${SRV}" >&2 || true
  exit 21
fi

EXTRA_ARGS=()
if [ "${SUITE}" = "general_canary" ]; then
  EXTRA_ARGS+=(--temperature 0.0 --seeds 42)
fi
if [ -n "${COMPARE_BASE}" ] && [ -f "${COMPARE_BASE}" ]; then
  EXTRA_ARGS+=(--compare-base "${COMPARE_BASE}")
fi

python3 "${REPO}/ft_mistral/pipeline/eval_model_cli.py" \
  --base-url "http://127.0.0.1:${PORT}/v1" --model eval_model \
  --items "${IT}" --data-sha256 "${SHA}" --suite-type "${SUITE}" \
  --out-dir "${OD}" --concurrency 16 "${EXTRA_ARGS[@]}"

docker rm -f "${SRV}" >/dev/null 2>&1 || true
