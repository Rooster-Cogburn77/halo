#!/usr/bin/env bash
set -euo pipefail
cd /workspace
PIPE="/outputs/ft_nemotron/pipeline"
ARM="${GRPO_ARM:-arm_a}"
INIT_PREFIX="${STAGE3_INIT_PREFIX:-runs/sft1_code_v3}"
CFG="/outputs/ft_nemotron/configs/grpo_${ARM}_v3.yaml"
test -f "${CFG}"
rm -rf /tmp/inputs/sft1_code_v3 "/tmp/runs/stage3_${ARM}_v3"
python3 "${PIPE}/bucket_io.py" pull-dir --prefix "${INIT_PREFIX}" --local /tmp/inputs/sft1_code_v3 --verify-checkpoint
torchrun --nproc_per_node=1 /workspace/scripts/training/grpo/offline.py "${CFG}"
CKPT=$(ls -dt "/tmp/runs/stage3_${ARM}_v3"/checkpoint-* 2>/dev/null | head -n 1 || true)
if [ -z "${CKPT}" ]; then CKPT="/tmp/runs/stage3_${ARM}_v3"; fi
test -f "${CKPT}/config.json" && test -f "${CKPT}/model.safetensors.index.json"
if [ -f "${CKPT}/adapter_config.json" ]; then echo "WARN: adapter_config.json present beside merged model.safetensors.index.json"; fi
python3 "${PIPE}/bucket_io.py" push-dir --local "${CKPT}" --prefix "runs/stage3_${ARM}_v3" --delete --verify-checkpoint
