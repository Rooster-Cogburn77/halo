#!/usr/bin/env bash
# Zero-token public training reproduction for Track ft-nemotron (Halo hopper-1.3.0, 1x H200).
# Matches as-run schedule: SFT-1 (1 ep, pinned revision) -> GRPO Round-1 (2 ep, Epoch-2 final)
# -> GRPO Round-2 (2 ep cosine schedule, selecting Epoch-1 checkpoint-76 via sort -V | head -n 1).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_DIR="/tmp/ft_nemotron_public_data"
REPRO_DIR="/tmp/ft_nemotron_repro"
mkdir -p "${DATA_DIR}" "${REPRO_DIR}"

python3 -c "from huggingface_hub import snapshot_download; snapshot_download('RoosterCogburn77/nodehome-nemotron-code-patch-v3', repo_type='dataset', local_dir='${DATA_DIR}', allow_patterns=['train/*.jsonl'])"

cd "${REPO_DIR}"

# Stage 1: LoRA SFT (1 epoch -> single epoch checkpoint)
torchrun --nproc_per_node=1 scripts/training/sft.py ft_nemotron/configs/sft1_v5_public.yaml
SFT_CKPT="$(find "${REPRO_DIR}/sft1_v5" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
ln -sfn "${SFT_CKPT:-${REPRO_DIR}/sft1_v5}" "${REPRO_DIR}/sft1_v5_merged"

# Stage 2: Round-1 strict binary DAPO Offline GRPO (2 epochs -> Epoch-2 feeds Round-2, matching grpo_bin163_v5.sh)
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py ft_nemotron/configs/offline_grpo_bin163_v5_public.yaml
R1_CKPT="$(find "${REPRO_DIR}/grpo_r1_v5" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
ln -sfn "${R1_CKPT:-${REPRO_DIR}/grpo_r1_v5}" "${REPRO_DIR}/grpo_r1_v5_merged"

# Stage 3: Round-2 strict binary DAPO Offline GRPO (2-epoch cosine schedule; champion = Epoch-1 checkpoint-76)
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py ft_nemotron/configs/offline_grpo_r2_v5_public.yaml
R2_EP1_CKPT="$(find "${REPRO_DIR}/grpo_r2_v5" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | awk 'NR==1')"
test -n "${R2_EP1_CKPT}" && test -f "${R2_EP1_CKPT}/config.json"
ln -sfn "${R2_EP1_CKPT}" "${REPRO_DIR}/grpo_r2_v5_ep1"
echo "=== REPRODUCE_PUBLIC_COMPLETE CHAMPION_EP1=${R2_EP1_CKPT} SYMLINK=${REPRO_DIR}/grpo_r2_v5_ep1 ==="
