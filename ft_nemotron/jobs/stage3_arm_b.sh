#!/usr/bin/env bash
set -euo pipefail
cd /workspace
PIPE="/outputs/ft_nemotron/pipeline"
INIT_PREFIX="${STAGE3_INIT_PREFIX:-runs/sft2_merged}"

rm -rf /tmp/inputs/sft2_merged /tmp/runs/stage3_arm_b
python3 "${PIPE}/bucket_io.py" pull-dir \
  --prefix "${INIT_PREFIX}" \
  --local /tmp/inputs/sft2_merged \
  --verify-checkpoint

torchrun --nproc_per_node=1 /workspace/scripts/training/grpo/offline.py \
  /outputs/ft_nemotron/configs/offline_grpo_arm_b_ep1.yaml \
  --output_dir=/tmp/runs/stage3_arm_b \
  --overwrite_output_dir=true \
  --report_to=none

CKPT=$(ls -dt /tmp/runs/stage3_arm_b/checkpoint-* 2>/dev/null | head -n 1 || true)
if [ -z "${CKPT}" ]; then CKPT="/tmp/runs/stage3_arm_b"; fi
echo "PUBLISHING_STAGE3_ARM_B=${CKPT}"
python3 "${PIPE}/bucket_io.py" push-dir \
  --local "${CKPT}" \
  --prefix runs/stage3_arm_b \
  --delete \
  --verify-checkpoint
