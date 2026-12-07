#!/usr/bin/env bash
set -euo pipefail
cd /workspace
PIPE="/outputs/ft_nemotron/pipeline"
TARGET_PREFIX="${RFT_TARGET_PREFIX:-runs/rft_v5_code_v3}"
test -s /outputs/ft_nemotron/data/code_v3_splits/train_sft1/sft_rft_v5.jsonl
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
rm -rf /tmp/runs/rft_v5_code_v3
torchrun --nproc_per_node=1 /workspace/scripts/training/sft.py \
  /outputs/ft_nemotron/configs/sft_rft_v5_code_v3.yaml
CKPT=$(ls -dt /tmp/runs/rft_v5_code_v3/checkpoint-* 2>/dev/null | head -n 1 || true)
if [ -z "${CKPT}" ]; then CKPT="/tmp/runs/rft_v5_code_v3"; fi
ls -la "${CKPT}"
test -f "${CKPT}/config.json" && test -f "${CKPT}/model.safetensors.index.json"
echo "PUBLISHING_RFT_V5_CODE_V3=${CKPT} -> ${TARGET_PREFIX}"
python3 "${PIPE}/bucket_io.py" push-dir --local "${CKPT}" --prefix "${TARGET_PREFIX}" --delete --verify-checkpoint
