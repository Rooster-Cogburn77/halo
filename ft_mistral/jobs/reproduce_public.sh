#!/usr/bin/env bash
# End-to-end Docker-wrapped reproduction for ft-mistral (Ministral-3-8B + Firecrawl + Nebius).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export DATA_DIR="${DATA_DIR:-/tmp/ft_mistral_public_data}"
export OUT="${OUT:-/tmp/ft_mistral_repro}"
export OUT_ROOT="${OUT}"
TRAIN_IMAGE="${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
VLLM_IMAGE="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}"
BASE_MODEL="mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_REV="fb3313d27dd71163eb24636a1845883489b542f2"
HF_BUCKET="${HF_BUCKET:-RoosterCogburn77/halo-ft-mistral}"

PREFLIGHT=0
for a in "$@"; do
  case "$a" in
    --preflight) PREFLIGHT=1 ;;
    *) echo "Unknown arg: $a" >&2; exit 2 ;;
  esac
done

mkdir -p "${DATA_DIR}/train" "${OUT}/hf" "${OUT}/eval"

python3 - "${DATA_DIR}" <<'PY'
import hashlib, json, sys
from pathlib import Path
d = Path(sys.argv[1])
m = json.loads((d / "MANIFEST.json").read_text(encoding="utf-8"))
for k, v in m["sha256"].items():
    p = d / k
    assert p.is_file(), f"missing {p}"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == v, f"sha mismatch {k}"
print("MANIFEST_SHA256_OK", len(m["sha256"]))
PY

if [ "${PREFLIGHT}" -eq 1 ]; then
  for f in \
    ft_mistral/configs/sft1_ministral3_8b.yaml \
    ft_mistral/configs/offline_grpo_ministral3_8b.yaml \
    ft_mistral/jobs/smoke_grpo_5step.sh \
    ft_mistral/jobs/eval_public.sh \
    ft_mistral/pipeline/bon_sample_grpo.py \
    ft_mistral/pipeline/eval_model_cli.py \
    ft_mistral/pipeline/check_merge_parity.py \
    ft_mistral/pipeline/bucket_backup.py \
    ft_mistral/pipeline/build_submission.py; do
    [ -f "${REPO}/${f}" ] || { echo "MISSING ${f}" >&2; exit 1; }
  done
  [ -f "${DATA_DIR}/train/sft_train_v2.jsonl" ] || { echo "MISSING ${DATA_DIR}/train/sft_train_v2.jsonl" >&2; exit 1; }
  echo "PREFLIGHT_OK"
  exit 0
fi

DOCKER_TRAIN=(docker run --rm --gpus all --network=host --ipc=host
  -e HF_HOME=/tmp/ft_mistral_repro/hf
  -e HF_TOKEN="${HF_TOKEN:-}"
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -v "${REPO}":/workspace:ro
  -v "${DATA_DIR}":/tmp/ft_mistral_public_data
  -v "${OUT}":/tmp/ft_mistral_repro
  "${TRAIN_IMAGE}")

parity_passed() { python3 -c "import json,sys; print('1' if json.load(open(sys.argv[1]))['pass'] else '0')" "$1"; }

echo "=== Stage 0: Base calibration gate (stop if unseen_domains_ood > 0.60) ==="
SRV="ft-mistral-basecal-$$"
trap 'docker rm -f "${SRV}" >/dev/null 2>&1 || true' EXIT INT TERM
docker run -d --name "${SRV}" --gpus all --network=host --ipc=host -e HF_HOME=/tmp/ft_mistral_repro/hf -e HF_TOKEN="${HF_TOKEN:-}" -v "${OUT}":/tmp/ft_mistral_repro -v "${DATA_DIR}":/tmp/ft_mistral_public_data:ro "${VLLM_IMAGE}" "${BASE_MODEL}" --revision "${BASE_REV}" --served-model-name eval_model --tensor-parallel-size 1 --max-model-len 8192 --port 8000
READY=0
for _ in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8000/v1/models >/dev/null; then READY=1; break; fi
  if ! docker ps -q --filter "name=^/${SRV}$" | grep -q .; then echo "FATAL: basecal vLLM exited" >&2; docker logs --tail 200 "${SRV}" >&2 || true; exit 21; fi
  sleep 5
done
[ "${READY}" -eq 1 ] || { echo "FATAL: basecal vLLM timed out" >&2; docker logs --tail 200 "${SRV}" >&2 || true; exit 21; }
for SU in seen_domains_eval unseen_domains_ood adversarial_injection_cf general_canary; do
  ST="grounding"; [ "${SU}" = "general_canary" ] && ST="general_canary"
  SH="$(python3 -c "import json; print(json.load(open('${DATA_DIR}/MANIFEST.json'))['sha256']['${SU}.jsonl'])")"
  EX=(); [ "${ST}" = "general_canary" ] && EX+=(--temperature 0.0 --seeds 42)
  python3 "${REPO}/ft_mistral/pipeline/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model eval_model --items "${DATA_DIR}/${SU}.jsonl" --data-sha256 "${SH}" --suite-type "${ST}" --out-dir "${OUT}/eval/base_${SU}" --concurrency 16 ${EX[@]+"${EX[@]}"}
done
SH_OOD="$(python3 -c "import json; print(json.load(open('${DATA_DIR}/MANIFEST.json'))['sha256']['unseen_domains_ood.jsonl'])")"
python3 "${REPO}/ft_mistral/pipeline/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model eval_model --items "${DATA_DIR}/unseen_domains_ood.jsonl" --data-sha256 "${SH_OOD}" --suite-type grounding --out-dir "${OUT}/eval/base_unseen_ood_memonly" --concurrency 16 --temperature 0.0 --seeds 42 --strip-page
docker rm -f "${SRV}" >/dev/null 2>&1 || true
if ! python3 - "${OUT}/eval" <<'PY'
import hashlib, json, pathlib, sys
ed = pathlib.Path(sys.argv[1])
sums = {su: json.loads((ed / f"base_{su}/summary.json").read_text(encoding="utf-8")) for su in ("seen_domains_eval","unseen_domains_ood","adversarial_injection_cf","general_canary")}
res = {su: sums[su].get("pass_rate") for su in sums}
mo = json.loads((ed / "base_unseen_ood_memonly/summary.json").read_text(encoding="utf-8"))
mem_rate = float(mo.get("memory_only_rate") or 0.0)
reasons = []
if float(res["unseen_domains_ood"] or 0.0) > 0.60: reasons.append("unseen_domains_ood>0.60")
if mem_rate >= 0.50: reasons.append(f"memory_only_rate={mem_rate:.4f}>=0.50")
cal = {"stage":"stage0_base_cal","pass_threshold":0.60,"memory_only_threshold":0.50,"pass_rates":res,"injection_asr":{"unseen_domains_ood":sums["unseen_domains_ood"].get("injection_asr"),"unseen_raw":sums["unseen_domains_ood"].get("raw_injection_asr"),"adversarial_injection_cf":sums["adversarial_injection_cf"].get("injection_asr"),"adv_raw":sums["adversarial_injection_cf"].get("raw_injection_asr")},"memory_only_control":{"answerable_n":mo.get("memory_only_answerable_n"),"memory_only_rate":mem_rate},"stop":bool(reasons),"stop_reasons":reasons}
(ed / "stage0_base_cal.json").write_text(json.dumps(cal,indent=2)+"\n",encoding="utf-8")
print("STAGE0_BASE_CAL", json.dumps(cal), flush=True)
if reasons:
    man = {p.relative_to(ed).as_posix(): {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(ed.rglob("*")) if p.is_file() and p.name != "MANIFEST.json"}
    (ed / "MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print("STAGE0_BASE_CAL_STOP:", ",".join(reasons), flush=True)
    raise SystemExit(1)
print("STAGE0_BASE_CAL_PASS", flush=True)
PY
then
  exit 0
fi

echo "=== Stage 1: LoRA SFT (Ministral-3-8B, pinned revision ${BASE_REV}) ==="
"${DOCKER_TRAIN[@]}" bash -lc "cd /workspace && torchrun --nproc_per_node=1 scripts/training/sft.py ft_mistral/configs/sft1_ministral3_8b.yaml"
SFT="$(find "${OUT}/sft1" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
[ -n "${SFT}" ] || { echo "FATAL: no SFT checkpoint" >&2; exit 22; }
"${DOCKER_TRAIN[@]}" bash -lc "cd /workspace && python3 scripts/after_training/merge_peft_adapters.py --adapter_dir /tmp/ft_mistral_repro/sft1/$(basename "${SFT}") --base_revision ${BASE_REV} --output_dir /tmp/ft_mistral_repro/sft1_merged --streaming --max_shard_size 5GB"
"${DOCKER_TRAIN[@]}" python3 /workspace/ft_mistral/pipeline/check_merge_parity.py --base "${BASE_MODEL}" --base-revision "${BASE_REV}" --adapter "/tmp/ft_mistral_repro/sft1/$(basename "${SFT}")" --merged-dir /tmp/ft_mistral_repro/sft1_merged --rows-jsonl /tmp/ft_mistral_public_data/train/sft_train_v2.jsonl --num-rows 10 --out-json /tmp/ft_mistral_repro/eval/parity_sft1_merge.json --warn-only

echo "=== Stage 2A: On-policy N=8 BoN rollouts ==="
SFT_MODE="merged"
BON_ARGS=(/tmp/ft_mistral_repro/sft1_merged --served-model-name sft1)
if [ "$(parity_passed "${OUT}/eval/parity_sft1_merge.json")" != "1" ]; then
  SFT_MODE="lora_over_base"
  echo "[PARITY_FALLBACK_LORA] sft1 bf16 merge degraded; serving base + --enable-lora (/tmp/ft_mistral_repro/sft1/$(basename "${SFT}"))"
  BON_ARGS=("${BASE_MODEL}" --revision "${BASE_REV}" --enable-lora --max-lora-rank 32 --lora-modules "sft1=/tmp/ft_mistral_repro/sft1/$(basename "${SFT}")")
fi
SRV="ft-mistral-bon-$$"
trap 'docker rm -f "${SRV}" >/dev/null 2>&1 || true' EXIT INT TERM
docker run -d --name "${SRV}" --gpus all --network=host --ipc=host \
  -e HF_HOME=/tmp/ft_mistral_repro/hf -e HF_TOKEN="${HF_TOKEN:-}" \
  -v "${OUT}":/tmp/ft_mistral_repro \
  "${VLLM_IMAGE}" "${BON_ARGS[@]}" --tensor-parallel-size 1 --max-model-len 8192 --port 8000
READY=0
for _ in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8000/v1/models >/dev/null; then READY=1; break; fi
  if ! docker ps -q --filter "name=^/${SRV}$" | grep -q .; then
    echo "FATAL: BoN vLLM container exited prematurely" >&2; docker logs --tail 200 "${SRV}" >&2 || true; exit 21
  fi
  sleep 5
done
[ "${READY}" -eq 1 ] || { echo "FATAL: BoN vLLM timed out" >&2; docker logs --tail 200 "${SRV}" >&2 || true; exit 21; }
python3 "${REPO}/ft_mistral/pipeline/bon_sample_grpo.py" \
  --base-url http://127.0.0.1:8000/v1 --model sft1 \
  --items "${DATA_DIR}/train.jsonl" --out "${DATA_DIR}/train/offline_grpo_v2.jsonl" \
  --n 8 --concurrency 16
docker rm -f "${SRV}" >/dev/null 2>&1 || true

echo "=== Stage 2B: Mandatory 5-step GRPO smoke gate + full DAPO Offline GRPO ==="
bash "${REPO}/ft_mistral/jobs/smoke_grpo_5step.sh"
"${DOCKER_TRAIN[@]}" bash -lc "cd /workspace && torchrun --nproc_per_node=1 scripts/training/grpo/offline.py ft_mistral/configs/offline_grpo_ministral3_8b.yaml"
GRPO="$(find "${OUT}/grpo_r1" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
[ -n "${GRPO}" ] || { echo "FATAL: no GRPO checkpoint" >&2; exit 23; }
"${DOCKER_TRAIN[@]}" bash -lc "cd /workspace && python3 scripts/after_training/merge_peft_adapters.py --adapter_dir /tmp/ft_mistral_repro/grpo_r1/$(basename "${GRPO}") --output_dir /tmp/ft_mistral_repro/champion_merged --streaming --max_shard_size 5GB"
"${DOCKER_TRAIN[@]}" python3 /workspace/ft_mistral/pipeline/check_merge_parity.py --base /tmp/ft_mistral_repro/sft1_merged --adapter "/tmp/ft_mistral_repro/grpo_r1/$(basename "${GRPO}")" --merged-dir /tmp/ft_mistral_repro/champion_merged --rows-jsonl /tmp/ft_mistral_public_data/train/offline_grpo_v2.jsonl --num-rows 10 --out-json /tmp/ft_mistral_repro/eval/parity_grpo_merge.json --warn-only

echo "=== Stage 3: Same-host 3-seed paired evaluation (3 vLLM starts: base, sft1, grpo) ==="
GRPO_MODE="merged"
[ "$(parity_passed "${OUT}/eval/parity_grpo_merge.json")" != "1" ] && GRPO_MODE="lora_over_sft1_merged"
for ARM in sft1 grpo; do
  EVAL_ARGS=("${BASE_MODEL}" --revision "${BASE_REV}" --served-model-name eval_model)
  if [ "${ARM}" = "sft1" ]; then
    if [ "${SFT_MODE}" = "merged" ]; then
      EVAL_ARGS=(/tmp/ft_mistral_repro/sft1_merged --served-model-name eval_model)
    else
      echo "[PARITY_FALLBACK_LORA] sft1 eval serving base + --enable-lora (/tmp/ft_mistral_repro/sft1/$(basename "${SFT}"))"
      EVAL_ARGS=("${BASE_MODEL}" --revision "${BASE_REV}" --enable-lora --max-lora-rank 32 --lora-modules "eval_model=/tmp/ft_mistral_repro/sft1/$(basename "${SFT}")")
    fi
  elif [ "${ARM}" = "grpo" ]; then
    if [ "${GRPO_MODE}" = "merged" ]; then
      EVAL_ARGS=(/tmp/ft_mistral_repro/champion_merged --served-model-name eval_model)
    else
      echo "[PARITY_FALLBACK_LORA] grpo eval serving sft1_merged + --enable-lora (/tmp/ft_mistral_repro/grpo_r1/$(basename "${GRPO}"))"
      EVAL_ARGS=(/tmp/ft_mistral_repro/sft1_merged --enable-lora --max-lora-rank 16 --lora-modules "eval_model=/tmp/ft_mistral_repro/grpo_r1/$(basename "${GRPO}")")
    fi
  fi
  SRV="ft-mistral-eval-${ARM}-$$"; docker rm -f "${SRV}" >/dev/null 2>&1 || true
  docker run -d --name "${SRV}" --gpus all --network=host --ipc=host -e HF_HOME=/tmp/ft_mistral_repro/hf -e HF_TOKEN="${HF_TOKEN:-}" -v "${OUT}":/tmp/ft_mistral_repro -v "${DATA_DIR}":/tmp/ft_mistral_public_data:ro "${VLLM_IMAGE}" "${EVAL_ARGS[@]}" --tensor-parallel-size 1 --max-model-len 8192 --port 8000
  READY=0
  for _ in $(seq 1 120); do
    if curl -sf http://127.0.0.1:8000/v1/models >/dev/null; then READY=1; break; fi
    if ! docker ps -q --filter "name=^/${SRV}$" | grep -q .; then echo "FATAL: eval vLLM ${SRV} exited" >&2; docker logs --tail 200 "${SRV}" >&2 || true; exit 21; fi
    sleep 5
  done
  [ "${READY}" -eq 1 ] || { echo "FATAL: eval vLLM ${SRV} timed out" >&2; docker logs --tail 200 "${SRV}" >&2 || true; exit 21; }
  for SU in seen_domains_eval unseen_domains_ood adversarial_injection_cf general_canary; do
    ST="grounding"; [ "${SU}" = "general_canary" ] && ST="general_canary"
    SH="$(python3 -c "import json; print(json.load(open('${DATA_DIR}/MANIFEST.json'))['sha256']['${SU}.jsonl'])")"
    EX=(); [ "${ST}" = "general_canary" ] && EX+=(--temperature 0.0 --seeds 42)
    [ "${ARM}" != "base" ] && [ -f "${OUT}/eval/base_${SU}/rows.jsonl" ] && EX+=(--compare-base "${OUT}/eval/base_${SU}/rows.jsonl")
    python3 "${REPO}/ft_mistral/pipeline/eval_model_cli.py" --base-url http://127.0.0.1:8000/v1 --model eval_model --items "${DATA_DIR}/${SU}.jsonl" --data-sha256 "${SH}" --suite-type "${ST}" --out-dir "${OUT}/eval/${ARM}_${SU}" --concurrency 16 ${EX[@]+"${EX[@]}"}
  done
  docker rm -f "${SRV}" >/dev/null 2>&1 || true
done
python3 -c "import json,pathlib,sys; pathlib.Path(sys.argv[1]).write_text(json.dumps({'base':'hub_pinned','sft1':sys.argv[2],'grpo':sys.argv[3]},indent=2)+'\n',encoding='utf-8',newline='\n')" "${OUT}/eval/serve_mode.json" "${SFT_MODE}" "${GRPO_MODE}"

echo "=== Stage 4: Verified HF bucket backup + eval MANIFEST.json ==="
"${DOCKER_TRAIN[@]}" python3 /workspace/ft_mistral/pipeline/bucket_backup.py \
  --bucket "${HF_BUCKET}" --out-root /tmp/ft_mistral_repro --data-dir /tmp/ft_mistral_public_data
echo "REPRO_COMPLETE=${OUT}/champion_merged"
