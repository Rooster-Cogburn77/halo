#!/usr/bin/env bash
set -euo pipefail
cd /workspace
PIPE="/outputs/ft_nemotron/pipeline"

echo "=== STAGE 0B-RETEST (SFT-ONLY -> /tmp/runs/dry_sft -> synchronous sync_bucket) ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
df -h /tmp /outputs || true
echo "HF_HOME=${HF_HOME:-UNSET} FT_NEMOTRON_BUCKET=${FT_NEMOTRON_BUCKET:-UNSET}"

rm -rf /tmp/runs/dry_sft
torchrun --nproc_per_node=1 /workspace/scripts/training/sft.py \
  /outputs/ft_nemotron/configs/dry_sft_ep1.yaml

CKPT="/tmp/runs/dry_sft/checkpoint-2"
if [ ! -d "${CKPT}" ]; then
  echo "ERROR: expected merged checkpoint dir ${CKPT} missing"
  ls -la /tmp/runs/dry_sft || true
  exit 1
fi
ls -lh "${CKPT}"
du -sh "${CKPT}"
if [ -f "${CKPT}/adapter_config.json" ]; then
  echo "ERROR: unmerged adapter_config.json present in ${CKPT}"
  exit 1
fi
echo "MERGED_EXPORT_NO_ADAPTER_CONFIG=true"

echo "=== SYNCHRONOUS BUCKET PUSH + WEIGHT_MAP VERIFY ==="
python3 "${PIPE}/bucket_io.py" push-dir \
  --local "${CKPT}" \
  --prefix runs/dry_sft \
  --delete \
  --verify-checkpoint

echo "=== STAGE 0B-RETEST TRAIN + SYNC COMPLETE ==="
