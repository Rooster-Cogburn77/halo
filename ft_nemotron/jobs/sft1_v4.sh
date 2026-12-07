#!/usr/bin/env bash
set -euo pipefail
cd /workspace
PIPE="/outputs/ft_nemotron/pipeline"
TARGET_PREFIX="${SFT_TARGET_PREFIX:-runs/sft1_v4_code_v3}"
test -f /outputs/ft_nemotron/data/code_v3_splits/train_sft1/sft_train_v4.jsonl
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
rm -rf /tmp/runs/sft1_v4_code_v3
torchrun --nproc_per_node=1 /workspace/scripts/training/sft.py \
  /outputs/ft_nemotron/configs/sft1_v4_code_v3.yaml
CKPT=$(ls -dt /tmp/runs/sft1_v4_code_v3/checkpoint-* 2>/dev/null | head -n 1 || true)
if [ -z "${CKPT}" ]; then CKPT="/tmp/runs/sft1_v4_code_v3"; fi
test -f "${CKPT}/config.json" && test -f "${CKPT}/model.safetensors.index.json"
if [ -f "${CKPT}/adapter_config.json" ]; then echo "WARN: adapter_config.json present beside merged model.safetensors.index.json"; fi
echo "PUBLISHING_SFT1_V4_CODE_V3=${CKPT} -> ${TARGET_PREFIX}"
python3 "${PIPE}/bucket_io.py" push-dir --local "${CKPT}" --prefix "${TARGET_PREFIX}" --delete --verify-checkpoint
