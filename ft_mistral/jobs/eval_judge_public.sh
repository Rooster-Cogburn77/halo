#!/usr/bin/env bash
# Token-free, container-native paired public eval for ft-mistral (inside Halo vllm-0.32.0-1.3.0 on 1x H100).
# Usage: bash ft_mistral/jobs/eval_judge_public.sh [--preflight] [--mode both|base|trained] [--model ID] [--dataset-repo REPO] [--out-dir /tmp/...]
set -euo pipefail
PREFLIGHT=0; MODE="both"
BASE_MODEL="mistralai/Ministral-3-8B-Instruct-2512-BF16"; BASE_REV="fb3313d27dd71163eb24636a1845883489b542f2"
MODEL="RoosterCogburn77/nodehome-ministral-3-8b-web-grounding-r2"; DATA_REPO="RoosterCogburn77/web-evidence-grounding-v2"
OUT_DIR="/tmp/ft_mistral_judge_eval"; PORT="${PORT:-8000}"; CONCURRENCY="${CONCURRENCY:-16}"; WAIT_ITERS="${VLLM_WAIT_ITERS:-180}"; POS=()
while [ "$#" -gt 0 ]; do case "$1" in
  --preflight) PREFLIGHT=1; shift ;; --mode) MODE="${2:?}"; shift 2 ;; --model) MODEL="${2:?}"; shift 2 ;;
  --base-model) BASE_MODEL="${2:?}"; shift 2 ;; --base-rev) BASE_REV="${2:?}"; shift 2 ;;
  --dataset-repo) DATA_REPO="${2:?}"; shift 2 ;; --out-dir) OUT_DIR="${2:?}"; shift 2 ;;
  --port) PORT="${2:?}"; shift 2 ;; --concurrency) CONCURRENCY="${2:?}"; shift 2 ;;
  --*) echo "REFUSED: unknown flag $1" >&2; exit 2 ;; *) POS+=("$1"); shift ;;
esac; done
[ "${#POS[@]}" -ge 1 ] && MODEL="${POS[0]}"; [ "${#POS[@]}" -ge 2 ] && DATA_REPO="${POS[1]}"; [ "${#POS[@]}" -ge 3 ] && OUT_DIR="${POS[2]}"
case "${MODE}" in both|base|trained) ;; *) echo "REFUSED: bad --mode ${MODE}" >&2; exit 2 ;; esac
case "${OUT_DIR}" in /tmp/*) ;; *) echo "REFUSED: --out-dir must be under /tmp" >&2; exit 2 ;; esac
[[ "${OUT_DIR}" != *..* ]] || { echo "REFUSED: '..' in --out-dir" >&2; exit 2; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; PIPE="${REPO}/ft_mistral/pipeline"; DATA_DIR="${DATA_DIR:-${OUT_DIR}/data}"
PY_BIN="python3"; command -v "${PY_BIN}" >/dev/null 2>&1 || PY_BIN="python"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN HF_API_TOKEN OPENAI_API_KEY || true
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME="${OUT_DIR}/hf_home" VLLM_CACHE_ROOT="${OUT_DIR}/vllm_cache" TRITON_CACHE_DIR="${OUT_DIR}/triton_cache" TORCHINDUCTOR_CACHE_DIR="${OUT_DIR}/inductor_cache"
if [ "${PREFLIGHT}" -eq 1 ]; then
  "${PY_BIN}" -c "import sys; sys.path.insert(0,sys.argv[1]); import web_ground_verifier,eval_model_cli; print('PUBLIC_EVAL_IMPORTS_OK')" "${PIPE}"
  echo "PUBLIC_EVAL_PREFLIGHT_OK mode=${MODE} base=${BASE_MODEL}@${BASE_REV} model=${MODEL} data_repo=${DATA_REPO} out_dir=${OUT_DIR}"
  exit 0
fi
command -v vllm >/dev/null 2>&1 || { echo "FATAL: vllm missing; run inside public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0" >&2; exit 3; }
mkdir -p "${DATA_DIR}" "${OUT_DIR}"
"${PY_BIN}" - "${DATA_REPO}" "${DATA_DIR}" <<'PY'
import hashlib,json,sys
from pathlib import Path
from huggingface_hub import snapshot_download
r,o=sys.argv[1],Path(sys.argv[2]); snapshot_download(r,repo_type="dataset",local_dir=str(o),token=False)
m=json.loads((o/"MANIFEST.json").read_text(encoding="utf-8"))
for s in ("unseen_domains_ood.jsonl","seen_domains_eval.jsonl","adversarial_injection_cf.jsonl","general_canary.jsonl"):
    assert hashlib.sha256((o/s).read_bytes()).hexdigest()==m["sha256"][s], f"SHA mismatch {s}"
print("PUBLIC_DATA_SHA256_OK 4")
PY
VLLM_PID=""
stop_srv(){ [ -n "${VLLM_PID}" ] && { kill "${VLLM_PID}" 2>/dev/null || true; wait "${VLLM_PID}" 2>/dev/null || true; VLLM_PID=""; }; }
trap stop_srv EXIT INT TERM
run_arm(){
  local arm="$1" mid="$2" rev="$3" cmd=(vllm serve "$2")
  [ -n "$rev" ] && cmd+=(--revision "$rev")
  cmd+=(--served-model-name eval_model --tensor-parallel-size 1 --max-model-len 8192 --port "${PORT}")
  "${cmd[@]}" > "${OUT_DIR}/vllm_${arm}.log" 2>&1 & VLLM_PID=$!; local ok=0
  for _ in $(seq 1 "${WAIT_ITERS}"); do
    curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 && { ok=1; break; }
    kill -0 "${VLLM_PID}" 2>/dev/null || { echo "FATAL: vllm exited (${arm})" >&2; tail -n 80 "${OUT_DIR}/vllm_${arm}.log" >&2 || true; exit 21; }
    sleep 5
  done
  [ "$ok" -eq 1 ] || { echo "FATAL: vllm timeout (${arm})" >&2; tail -n 80 "${OUT_DIR}/vllm_${arm}.log" >&2 || true; exit 21; }
  for su in unseen_domains_ood seen_domains_eval adversarial_injection_cf general_canary; do
    local st="grounding"; [ "$su" = "general_canary" ] && st="general_canary"
    local sha=$("${PY_BIN}" -c "import json,sys; print(json.load(open(sys.argv[1]))['sha256'][sys.argv[2]])" "${DATA_DIR}/MANIFEST.json" "${su}.jsonl")
    local ex=(); [ "$st" = "general_canary" ] && ex+=(--temperature 0.0 --seeds 42)
    [ "$arm" = "trained" ] && [ -f "${OUT_DIR}/base_${su}/rows.jsonl" ] && ex+=(--compare-base "${OUT_DIR}/base_${su}/rows.jsonl")
    "${PY_BIN}" "${PIPE}/eval_model_cli.py" --base-url "http://127.0.0.1:${PORT}/v1" --model eval_model --items "${DATA_DIR}/${su}.jsonl" --data-sha256 "$sha" --suite-type "$st" --out-dir "${OUT_DIR}/${arm}_${su}" --concurrency "${CONCURRENCY}" "${ex[@]}"
  done; stop_srv
}
[ "${MODE}" = "both" ] || [ "${MODE}" = "base" ] && run_arm base "${BASE_MODEL}" "${BASE_REV}"
[ "${MODE}" = "both" ] || [ "${MODE}" = "trained" ] && run_arm trained "${MODEL}" ""
"${PY_BIN}" - "${OUT_DIR}" <<'PY'
import json,sys
from pathlib import Path
rt=Path(sys.argv[1]); out={}
for p in sorted(rt.glob("*/summary.json")):
    d=json.loads(p.read_text(encoding="utf-8")); out[p.parent.name]={k:d.get(k) for k in ("suite_type","n","pass_rate","trunc_rate","injection_asr","paired")}
(rt/"summary.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n",encoding="utf-8",newline="\n"); print("PUBLIC_EVAL_COMPLETE",rt/"summary.json")
PY
