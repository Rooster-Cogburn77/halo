#!/usr/bin/env bash
set -euo pipefail
cd /workspace
PIPE="/outputs/ft_nemotron/pipeline"
TARGET_PREFIX="${SFT_TARGET_PREFIX:-runs/sft1}"

rm -rf /tmp/runs/sft1
torchrun --nproc_per_node=1 /workspace/scripts/training/sft.py \
  /outputs/ft_nemotron/configs/sft_lora_ep1.yaml \
  --output_dir=/tmp/runs/sft1 \
  --overwrite_output_dir=true \
  --report_to=none

CKPT=$(ls -dt /tmp/runs/sft1/checkpoint-* 2>/dev/null | head -n 1 || true)
if [ -z "${CKPT}" ]; then CKPT="/tmp/runs/sft1"; fi
echo "PUBLISHING_SFT_CKPT=${CKPT} -> ${TARGET_PREFIX}"
ls -lh "${CKPT}"
python3 "${PIPE}/bucket_io.py" push-dir \
  --local "${CKPT}" \
  --prefix "${TARGET_PREFIX}" \
  --delete \
  --verify-checkpoint
