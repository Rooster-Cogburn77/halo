#!/usr/bin/env bash
# ft_inkling/reproduce.sh: the lane's stages on one H100 80 GB host with Docker, NVIDIA driver >= R580 and >= 150 GB free
# under $SCRATCH. Every artifact is written outside the checkout, under $SCRATCH (default /tmp/ft_inkling), which the
# containers mount at the same path. Training and evaluation run inside the Halo image; nothing runs bare on the host
# but this script, the stdlib data generator and sha256sum.
#
#   bash ft_inkling/reproduce.sh --stage preflight   # files, driver, disk: nothing is launched
#   bash ft_inkling/reproduce.sh --stage stage0      # the base model alone, before any trainer: the claim's baseline
#   bash ft_inkling/reproduce.sh --stage data        # the task's splits + MANIFEST.json
#   bash ft_inkling/reproduce.sh --stage smoke       # the base decode first, then 5 optimizer steps of the SFT config
#   bash ft_inkling/reproduce.sh --stage train       # the task's splits, then the LoRA SFT
#   bash ft_inkling/reproduce.sh --stage eval        # the task's splits, then the trained arm (needs `train`'s adapter)
#   bash ft_inkling/reproduce.sh --stage all
#
# Every stage that trains or evaluates generates the data first, and refuses to start the trainer until the file the
# config names exists and is not empty: a stage never reads data that no stage wrote.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
SCRATCH="${SCRATCH:-/tmp/ft_inkling}"
TRAIN_IMAGE="${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
MODEL="thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
SEEDS="${SEEDS:-42,137,2026}"
STAGE="all"
for a in "$@"; do
  case "$a" in
    --stage=*) STAGE="${a#--stage=}" ;;
    *) echo "Unknown argument: $a" >&2; exit 2 ;;
  esac
done
mkdir -p "$SCRATCH/data" "$SCRATCH/eval" "$SCRATCH/hf"

DOCKER=(docker run --rm --gpus all --network=host --ipc=host
  -e HF_HOME="$SCRATCH/hf" -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e TOKENIZERS_PARALLELISM=false
  -v "$REPO_ROOT":/workspace:ro -v "$SCRATCH":"$SCRATCH" -w /workspace "$TRAIN_IMAGE")

# A stage list contains each name it lists, and `all` contains every one of them.
has() { [[ "$STAGE" == "all" || " $STAGE " == *" $1 "* ]]; }

echo "=== ft-inkling reproduce.sh (stage=$STAGE scratch=$SCRATCH image=$TRAIN_IMAGE) ==="
if has preflight; then
  for f in ft_inkling/adjudicate_v1.py ft_inkling/eval_model_cli.py ft_inkling/engine_transformers.py ft_inkling/reply_channels.py \
           ft_inkling/configs/sft_inkling2_mini_lora.yaml; do
    [ -f "$REPO_ROOT/$f" ] && echo "  [PASS] $f" || { echo "  [FAIL] missing $f" >&2; exit 1; }
  done
  if command -v nvidia-smi >/dev/null 2>&1; then
    DRV="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | cut -d. -f1)"
    echo "  [INFO] nvidia driver major=$DRV (Halo 1.3.0 needs >= 580)"
  fi
  FREE_GB="$(df -BG --output=avail "$SCRATCH" | tail -n1 | tr -dc '0-9')"
  echo "  [INFO] $SCRATCH free ${FREE_GB}G (the lane needs >= 150G)"
fi
[[ "$STAGE" == "preflight" ]] && { echo "=== preflight done, nothing launched ==="; exit 0; }

# Every dataset path the training config names: the trainer reads each one, so each must exist and be non-empty
# before a trainer starts. Read from the config itself, never assumed.
config_dataset_paths() {
  sed -n '/^dataset:/,/^[^[:space:]-]/p' "$HERE/configs/sft_inkling2_mini_lora.yaml" | sed -n 's/^[[:space:]]*-[[:space:]]*//p'
}
# Every stage that trains or evaluates brings the data stage with it.
needs_data=0
if has data || has stage0 || has smoke || has train || has eval; then
  needs_data=1
fi
if [ "$needs_data" = 1 ]; then
  echo "=== Stage: the task's splits ==="
  python3 "$HERE/adjudicate_v1.py" --out-dir "$SCRATCH/data" --check
fi
if has stage0 || has smoke || has train || has eval; then
  DATASETS="$(config_dataset_paths)"
  [ -n "$DATASETS" ] || { echo "  [FAIL] the training config names no dataset path" >&2; exit 1; }
  while IFS= read -r path; do
    [ -n "$path" ] || continue
    [ -s "$path" ] || { echo "  [FAIL] $path is missing or empty after the data stage: the trainer reads it and would read nothing" >&2; exit 1; }
  done <<< "$DATASETS"
fi

# The claim's baseline is decoded before any trainer exists in the run, so a failed or stopped training stage cannot
# cost the lane its comparison. The eval stage reuses it. Effort and cap are the pre-registration's, from smoke 3's
# measured clock; the twin slice is whole pairs (half a pair measures nothing).
if has stage0 || has all; then
  echo "=== Stage 0: the base model alone, before any trainer (the claim's own baseline) ==="
  "${DOCKER[@]}" python ft_inkling/eval_model_cli.py run --engine "transformers:$MODEL" --data "$SCRATCH/data" \
    --splits eval_seen,counterfactual,canary --slice counterfactual:20 --seeds "" --max-new-tokens 2048 --batch-size 8 \
    --reasoning-effort low --out-dir "$SCRATCH/eval/base"
fi

if has all; then
  "${DOCKER[@]}" python ft_inkling/stage_gate.py --summary "$SCRATCH/eval/base/summary.json" \
    || { echo "  [STOP] stage0's gate did not pass; the trainer does not start" >&2; exit 3; }
fi

if [ "$STAGE" = "smoke" ]; then
  # The decode comes before the steps, as stage0 does before train: the engine's path is proven on the base alone in
  # minutes, and nothing the trainer does can cost it. Two decodes, greedy, every batch timed and its tokens counted:
  # an even slice of eval_seen, which sets the token cap from the thinking the real task provokes, and the canary, which
  # shows the engine reads an answer at all. The lower effort runs first: it is the measurement the effort is chosen
  # from (the lead's ruling of Dec 8, 19:00 CT). 2,048 is a measuring cap: what a reply spends is learned here.
  for effort in low default; do
    if [ "$effort" != default ]; then extra=(--reasoning-effort "$effort"); else extra=(); fi
    echo "=== Stage: in-process decode at effort $effort: 16 of eval_seen and the 60 canaries, greedy (the engine, the channel reading, the clock) ==="
    "${DOCKER[@]}" python ft_inkling/eval_model_cli.py run --engine "transformers:$MODEL" --data "$SCRATCH/data" \
      --splits eval_seen,canary --slice eval_seen:16 --seeds "" --max-new-tokens 2048 --batch-size 8 "${extra[@]}" \
      --out-dir "$SCRATCH/eval/smoke/$effort"
  done
  echo "=== Stage: 5 optimizer steps of the SFT config (the memory gate for an 80 GB card) ==="
  "${DOCKER[@]}" python scripts/training/sft.py ft_inkling/configs/sft_inkling2_mini_lora.yaml \
    --max_steps=5 --save_strategy=no --eval_strategy=no --output_dir="$SCRATCH/smoke" --report_to=none
fi

if has train; then
  echo "=== Stage: LoRA SFT on Inkling-2-Mini, one card, rows capped at 4,096 tokens ==="
  "${DOCKER[@]}" python scripts/training/sft.py ft_inkling/configs/sft_inkling2_mini_lora.yaml
  ADAPTER="$(find "$SCRATCH/sft" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n1)"
  [ -n "$ADAPTER" ] && [ -f "$ADAPTER/adapter_config.json" ] || { echo "  [FAIL] no saved adapter under $SCRATCH/sft" >&2; exit 1; }
  echo "  adapter: $ADAPTER"
fi

if has eval; then
  # The same items, effort, cap and batch for both arms: the pre-registered comparison, greedy at effort low.
  EVAL_ARGS=(--splits eval_seen,counterfactual,canary --slice counterfactual:20 --seeds "" --max-new-tokens 2048 --batch-size 8 --reasoning-effort low)
  if [ -d "$SCRATCH/eval/base" ] && [ -f "$SCRATCH/eval/base/verdicts.jsonl" ]; then
    echo "=== Stage: the base arm is stage0's, decoded before any trainer ==="
  else
    echo "=== Stage: the base arm (stage0 did not run in this scratch) ==="
    "${DOCKER[@]}" python ft_inkling/eval_model_cli.py run --engine "transformers:$MODEL" --data "$SCRATCH/data" \
      "${EVAL_ARGS[@]}" --out-dir "$SCRATCH/eval/base"
  fi
  ADAPTER="$(find "$SCRATCH/sft" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n1)"
  [ -n "$ADAPTER" ] && [ -f "$ADAPTER/adapter_config.json" ] || { echo "  [FAIL] no saved adapter under $SCRATCH/sft" >&2; exit 1; }
  echo "=== Stage: the trained arm ($ADAPTER) ==="
  "${DOCKER[@]}" python ft_inkling/eval_model_cli.py run --engine "transformers:$MODEL:$ADAPTER" --data "$SCRATCH/data" \
    "${EVAL_ARGS[@]}" --out-dir "$SCRATCH/eval/trained"
  "${DOCKER[@]}" python ft_inkling/eval_model_cli.py summarize --base "$SCRATCH/eval/base" --trained "$SCRATCH/eval/trained" --out "$SCRATCH/eval/comparison.json"
  SFT_IF=; [ -d "$SCRATCH/sft" ] && SFT_IF=sft
( cd "$SCRATCH" && find data eval $SFT_IF -type f ! -name 'LANE_MANIFEST.json' -print0 | sort -z | xargs -0 sha256sum > LANE_MANIFEST.txt )
  echo "  lane manifest: $SCRATCH/LANE_MANIFEST.txt ($(wc -l < "$SCRATCH/LANE_MANIFEST.txt") files)"
fi
echo "=== reproduce.sh $STAGE complete ==="
