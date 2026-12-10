#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; DATA_DIR="${DATA_DIR:-/tmp/ft_mistral_public_data}"; OUT="${OUT:-/tmp/ft_mistral_repro}"
TRAIN_IMAGE="${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"; BM="mistralai/Ministral-3-8B-Instruct-2512-BF16"; BR="fb3313d27dd71163eb24636a1845883489b542f2"
mkdir -p "${OUT}/hf" "${OUT}/grpo_smoke5"; CFG="ft_mistral/configs/offline_grpo_ministral3_8b.yaml"
if [ ! -d "${OUT}/sft1_merged" ] || [ ! -f "${DATA_DIR}/train/offline_grpo_v2.jsonl" ]; then
  python3 - "${DATA_DIR}/train/sft_train_v2.jsonl" "${REPO}/${CFG}" "${OUT}/grpo_smoke5" "${BM}" "${BR}" <<'PY'
import json,pathlib,re,sys
sp,cp,od=map(pathlib.Path,sys.argv[1:4]);bm,br=sys.argv[4:6]
rs=[json.loads(l) for l in sp.read_text(encoding="utf-8").splitlines() if l.strip()][:20]
bad='{"status":"insufficient_evidence","answer":null,"citations":[],"evidence_quotes":[],"flags":[]}'
gs=[{"id":r["id"],"domain":r["domain"],"prompt":r["messages"][:2],"completions":[[{"role":"assistant","content":r["messages"][2]["content"] if k%2==0 else bad}] for k in range(8)],"rewards":[1.0 if k%2==0 else 0.0 for k in range(8)]} for r in rs]
(od/"smoke_groups.jsonl").write_text("\n".join(json.dumps(g) for g in gs)+"\n",encoding="utf-8")
tx=re.sub(r"(?m)^model_name_or_path:.*$",f"model_name_or_path: {bm}\nmodel_revision: {br}",cp.read_text(encoding="utf-8"),count=1)
(od/"smoke_config.yaml").write_text(tx.replace("/tmp/ft_mistral_public_data/train/offline_grpo_v2.jsonl","/tmp/ft_mistral_repro/grpo_smoke5/smoke_groups.jsonl"),encoding="utf-8")
PY
  CFG="/tmp/ft_mistral_repro/grpo_smoke5/smoke_config.yaml"
fi
docker run --rm --gpus all --network=host --ipc=host -e HF_HOME=/tmp/ft_mistral_repro/hf -e HF_TOKEN="${HF_TOKEN:-}" -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -v "${REPO}":/workspace:ro -v "${DATA_DIR}":/tmp/ft_mistral_public_data:ro -v "${OUT}":/tmp/ft_mistral_repro "${TRAIN_IMAGE}" bash -lc "cd /workspace && torchrun --nproc_per_node=1 scripts/training/grpo/offline.py ${CFG} --max_steps=5 --save_strategy=no --eval_strategy=no --output_dir=/tmp/ft_mistral_repro/grpo_smoke5"
echo "GRPO_5STEP_SMOKE_OK"
