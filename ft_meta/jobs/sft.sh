#!/usr/bin/env bash
# ft-meta Stage-1 SFT wrapper ([OP] packet item 3; [OP] GO catches of Dec 6; design §21/§22):
# kit overlay -> prereqs -> bucket preflight -> EXACT-tokenizer length preflight (fail-fast on the
# cap) -> LoRA SFT on NVMe (checkpoint-100 + the final checkpoint) -> the FINAL adapter resolved and
# recorded (FINAL_ADAPTER.json; adapters live in checkpoint-<step>/, never at the run root)
# -> verified pushes + readback.
#
# Mounted at /outputs/ft_meta/jobs/sft.sh inside the HF Jobs container (image hopper-1.3.0).
# KIT SOURCE: the clone's UNMODIFIED source @ 2e91de0e via jobs/kit_overlay.lib.sh — NOT the
# image's own /workspace, which is v1.3.0 @ 14a6ce319 and predates Muse Glimmer support and this
# very template (design §22).
# PREREQS (gated, staged to the bucket): ft_meta/kit (pipeline/stage_kit.py), the pinned template,
# the dataset at /outputs/ft_meta/data/train/sft_train.jsonl (build_sft_dataset.py output),
# configs/sft_lora_1gpu.yaml.
#
# Exit codes: 0 = trained, final adapter resolved, pushed; 3 = prereq / pin / length-preflight
# failure (all before the model downloads); 1 = training, bucket or push failure, or no final adapter;
# 4 = pushed, but the highest complete checkpoint is below the run's final step (STALE).
set -euo pipefail

CONFIG=/outputs/ft_meta/configs/sft_lora_1gpu.yaml
DATA=/outputs/ft_meta/data/train/sft_train.jsonl
TEMPLATE_PINNED=/outputs/ft_meta/muse-glimmer-reasoning-effort.jinja
TEMPLATE_SHA=d3b1ddb2ded615b720b6d853099747af76e6a141a5f5797856b905bb0e51bc56
RESULTS=/tmp/results/sft1
RUNS=/tmp/runs/sft1
BUCKET=RoosterCogburn77/halo-ft-meta
MODEL=meta-models/Muse-Glimmer-30B
REVISION=1297fd7dfeac4598948a5d15886968435c81c2b7
MAX_LENGTH=8192
KIT_SRC=/outputs/ft_meta/kit
KIT=/tmp/kit
KIT_COMMIT=2e91de0e3aab1387d608845ecc3ec119c7924775

mkdir -p "$RESULTS" "$RUNS"
if [ ! -f "$CONFIG" ] || [ ! -f "$DATA" ]; then
  echo "MISSING prereq (config / dataset)" >&2
  exit 3
fi
# shellcheck source=kit_overlay.lib.sh
source /outputs/ft_meta/jobs/kit_overlay.lib.sh
kit_overlay "$TEMPLATE_PINNED" "$TEMPLATE_SHA"

# [OP] fix #1: Python-API preflight (imports + one-file roundtrip).
python3 /outputs/ft_meta/pipeline/bucket_io.py preflight --bucket "$BUCKET"

# In-container REAL-tokenizer length preflight = the cap-enforcement point (a row over max_length is
# DROPPED by the trainer, never truncated — pipeline/sft_length_preflight.py).
echo "length preflight: EXACT tokenization with the real tokenizer (fail-fast on >$MAX_LENGTH)..."
python3 /outputs/ft_meta/pipeline/sft_length_preflight.py \
  --data "$DATA" \
  --template "$KIT/$KIT_TEMPLATE_REL" \
  --model "$MODEL" --revision "$REVISION" \
  --max-length "$MAX_LENGTH" \
  --report "$RESULTS/length_preflight.json"
echo "length preflight PASSED"

# From the kit root, with the clone live (PYTHONPATH set by kit_overlay): the yaml's chat_template
# is CWD-relative and resolves inside the kit.
cd "$KIT"
rc=0
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py "$CONFIG" 2>&1 | tee "$RESULTS/sft_train.log" || rc=$?
echo "training rc=$rc"

# The kit never writes adapter files at the output ROOT — every save is checkpoint-<step>/ (HF 5.24.1
# forces one at the final step), and TRL writes its OWN run card (README.md) at the root at the end of
# training. So nothing is copied (the first run's root-copy step refused that card as a name collision
# and turned a successful job into a non-zero exit): RESOLVE the final adapter (highest complete
# checkpoint) and record it. bon.sh / stage3.sh resolve the same way from the pulled run.
# 0 = final step; 4 = stale (highest complete checkpoint below the run's last step); 5 = none.
root_rc=0
python3 /outputs/ft_meta/pipeline/sft_adapter_root.py --run-dir "$RUNS" --write-pointer || root_rc=$?
echo "final-adapter rc=$root_rc"

# ALWAYS push — completed checkpoints survive a partial failure ([OP] fix #1).
push_rc=0
python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RUNS" --prefix runs/sft1 --bucket "$BUCKET" || { echo "RUNS PUSH FAILED" >&2; push_rc=1; }
python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix results/sft1 --bucket "$BUCKET" || { echo "RESULTS PUSH FAILED" >&2; push_rc=1; }

echo "--- runs/sft1 readback ---"
find "$RUNS" -mindepth 1 -maxdepth 2 -printf '%y %12s  %P\n' | sort -k3
echo "--- results/sft1 readback ---"
find "$RESULTS" -mindepth 1 -maxdepth 1 -type f -printf '%y %12s  %P\n' | sort -k3
echo "sft stage complete: training rc=$rc, final-adapter rc=$root_rc, push rc=$push_rc (runs/sft1 + results/sft1)"
if [ "$rc" -ne 0 ] || [ "$push_rc" -ne 0 ] || [ "$root_rc" -eq 5 ]; then
  exit 1
fi
if [ "$root_rc" -eq 4 ]; then
  echo "ADAPTER_ROOT_STALE: the highest complete checkpoint is below the run's final step" >&2
  exit 4
fi
exit 0
