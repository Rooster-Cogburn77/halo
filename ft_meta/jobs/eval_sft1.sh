#!/usr/bin/env bash
# ft-meta PAIRED post-Stage-1 eval (design §22; [OP] decision 4 + endorsement of Dec 6).
# ONE serve job on 1x H200: the BASE model with the two banked Stage-1 LoRA checkpoints mounted
# (checkpoint-100 = 0.5 epoch, checkpoint-200 = final), run on the three already-staged eval sets:
#   bird_probe        60 items  (BIRD dev; the calibration set)      suite "bird"
#   ood_real probe    50 items  (Spider; transfer guard, §17 column-permutation amendment ON)
#   B4 v3             72 items  (parametric ceiling guard — decision 4's deferred base measurement)
# Every arm reports the reasoning-collapse watch (pipeline/reasoning_stats.py, wired into
# eval_model_cli.py): mean/median to=self TOKENS (exact), stub rows, pass rate by reasoning-length
# tercile, sample traces. Each SFT arm is paired per (item, seed) against base: pass delta AND the
# reasoning-length ratio, split by whether the arm's reasoning halved.
#
# CONTROL ADDED (Dec 6): base is run a SECOND time on bird_probe at an 8,192-token generation cap.
# The saved bird_probe verdicts show base ended 17/120 sampled + 7/60 greedy rows with
# finish_reason=length at the locked 4,096 cap, all scored as failures — so an SFT arm that merely
# emits short plans would gain pass rate for NOT truncating. base@8192 is the reference that separates
# that from SQL skill.
#
# Mounted at /outputs/ft_meta/jobs/eval_sft1.sh inside the HF Jobs container (SERVE image).
# PREREQS (gated): template + the three datasets staged; Stage-1 pushed runs/sft1 with
# checkpoint-100 and checkpoint-200. Results are pushed after EACH dataset block, so a later
# failure or a timeout keeps every finished block.
set -euo pipefail

TEMPLATE=/outputs/ft_meta/muse-glimmer-reasoning-effort.jinja
BIRD=/outputs/ft_meta/data/bird_probe
OOD=/outputs/ft_meta/data/probe_oodreal
B4=/outputs/ft_meta/data/probe_b4_v3
RESULTS=/tmp/results/eval_sft1
RUNS=/tmp/runs/sft1
BUCKET=RoosterCogburn77/halo-ft-meta
MODEL=meta-models/Muse-Glimmer-30B
REVISION=1297fd7dfeac4598948a5d15886968435c81c2b7
CAP=4096            # the locked generation cap every earlier probe used
BASE_CAP_FAIR=8192  # base only on bird_probe: the no-truncation reference

for f in "$TEMPLATE" "$BIRD/items.jsonl" "$BIRD/MANIFEST.json" "$OOD/items_probe.jsonl" "$OOD/MANIFEST.json" \
  "$B4/items.jsonl" "$B4/MANIFEST.json"; do
  if [ ! -f "$f" ]; then
    echo "MISSING prereq: $f" >&2
    exit 3
  fi
done
mkdir -p "$RESULTS" "$RUNS"
# [OP] fix #1: Python-API preflight, then PULL the Stage-1 run to NVMe (size-verified).
python3 /outputs/ft_meta/pipeline/bucket_io.py preflight --bucket "$BUCKET"
python3 /outputs/ft_meta/pipeline/bucket_io.py pull-dir --prefix runs/sft1 --local "$RUNS" --bucket "$BUCKET"
for f in checkpoint-100/adapter_config.json checkpoint-100/adapter_model.safetensors \
  checkpoint-200/adapter_config.json checkpoint-200/adapter_model.safetensors; do
  if [ ! -f "$RUNS/$f" ]; then
    echo "MISSING Stage-1 artifact: runs/sft1/$f" >&2
    exit 3
  fi
done
echo "LoRA payload:"; du -sh "$RUNS"/checkpoint-100 "$RUNS"/checkpoint-200 2>/dev/null || true

BIRD_SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['dataset_sha256'])" "$BIRD/MANIFEST.json")
OOD_SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['probe_sha256'])" "$OOD/MANIFEST.json")
B4_SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['dataset_sha256'])" "$B4/MANIFEST.json")

# Base with the two LoRA checkpoints mounted (locked serve shape from bon.sh). --max-model-len 16384 is
# the bird_probe.sh deviation: BIRD prompts reach ~4.8k tokens and base@8192 needs the room.
# --max-loras 2 (peer review, Dec 6): vLLM's default is 1 GPU LoRA slot ("Max number of LoRAs in a single
# batch", config/lora.py:35), so two mounted modules would otherwise trade the single slot by LRU eviction
# between invocations — a path the manager's own comment flags as able to reassign slots under a running
# batch (lora/model_manager.py:1355-1357). Two slots keep both adapters resident; the cost is LoRA buffer
# memory scaled by max_loras x rank 64, negligible on 141 GB.
vllm serve "$MODEL" \
  --revision "$REVISION" \
  --enable-lora --max-lora-rank 64 --max-loras 2 \
  --lora-modules "sft100=$RUNS/checkpoint-100" "sft200=$RUNS/checkpoint-200" \
  --chat-template "$TEMPLATE" \
  --reasoning-parser muse_glimmer \
  --tool-call-parser muse_glimmer \
  --served-model-name base \
  --max-model-len 16384 \
  >"$RESULTS/vllm.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true' EXIT

echo "waiting for vLLM health (up to 40 min)..."
healthy=0
for i in $(seq 1 240); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
    healthy=1
    echo "healthy after ~$((i * 10))s"
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "vLLM died during startup (LoRA load is the first live use of this serve shape); last 60 log lines:" >&2
    tail -60 "$RESULTS/vllm.log" >&2
    python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix results/eval_sft1 --bucket "$BUCKET" || true
    exit 1
  fi
  sleep 10
done
if [ "$healthy" -ne 1 ]; then
  echo "vLLM never became healthy; last 60 log lines:" >&2
  tail -60 "$RESULTS/vllm.log" >&2
  python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix results/eval_sft1 --bucket "$BUCKET" || true
  exit 1
fi

push() {
  python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix results/eval_sft1 --bucket "$BUCKET" \
    || { echo "BUCKET PUSH FAILED — /tmp results die with the container" >&2; rc=1; }
}

# run_arm <arm> <cap> <out_subdir> <baseline_verdicts_or_empty> [eval_model_cli args...]
run_arm() {
  local arm="$1" cap="$2" out="$3" baseline="$4"
  shift 4
  mkdir -p "$RESULTS/$out"
  local cli=(
    python3 /outputs/ft_meta/pipeline/eval_model_cli.py
    --base-url http://127.0.0.1:8000/v1
    --arm "$arm"
    --max-tokens "$cap"
    --reasoning-tokenizer-model "$MODEL"
    --reasoning-tokenizer-revision "$REVISION"
    --out-dir "$RESULTS/$out"
  )
  if [ -n "$baseline" ]; then
    cli+=(--baseline-verdicts "$baseline")
  fi
  local t0=$SECONDS rc=0
  "${cli[@]}" "$@" || rc=$?
  echo "arm done: $out rc=$rc in $((SECONDS - t0))s"
  return "$rc"
}

# both_arms <arm> <cap> <out_prefix> <baseline_prefix_or_empty> [eval_model_cli args...]
# sampled (T=0.7, seeds 42,137) then greedy (T=0, seed 42) — the locked probe arms.
both_arms() {
  local arm="$1" cap="$2" prefix="$3" base_prefix="$4"
  shift 4
  local bs="" bg=""
  if [ -n "$base_prefix" ]; then
    bs="$RESULTS/${base_prefix}_sampled/verdicts.jsonl"
    bg="$RESULTS/${base_prefix}_greedy/verdicts.jsonl"
  fi
  local rc=0
  run_arm "$arm" "$cap" "${prefix}_sampled" "$bs" --seeds 42,137 --temperature 0.7 --top-k 20 "$@" || rc=1
  run_arm "$arm" "$cap" "${prefix}_greedy" "$bg" --temperature 0 --seeds 42 "$@" || rc=1
  return "$rc"
}

rc=0
# --- block 1: BIRD dev (the calibration set) -----------------------------------------------
both_arms base "$CAP" bird_base "" --suites bird --data-url "$BIRD" --data-sha256 "$BIRD_SHA" || rc=1
both_arms sft100 "$CAP" bird_sft100 bird_base --suites bird --data-url "$BIRD" --data-sha256 "$BIRD_SHA" || rc=1
both_arms sft200 "$CAP" bird_sft200 bird_base --suites bird --data-url "$BIRD" --data-sha256 "$BIRD_SHA" || rc=1
both_arms base "$BASE_CAP_FAIR" bird_base8k bird_base --suites bird --data-url "$BIRD" --data-sha256 "$BIRD_SHA" || rc=1
push

# --- block 2: Spider ood_real probe (transfer guard) --------------------------------------
# The §17 single-column-permutation amendment, as in the final eval. These rows are labelled suite "probe"
# inside a MANIFEST whose suite is "ood_real": the CLI finds them by corpus IDENTITY, and REFUSES the run if
# a request matches no row — its first version tested the scoring label and could never fire here, which
# would have scored all 450 Spider calls strict under an "amended" label (peer review, Dec 6).
both_arms base "$CAP" ood_base "" --suites probe --data-url "$OOD" --items-filename items_probe.jsonl \
  --data-sha256 "$OOD_SHA" --ood-column-permutation || rc=1
both_arms sft100 "$CAP" ood_sft100 ood_base --suites probe --data-url "$OOD" --items-filename items_probe.jsonl \
  --data-sha256 "$OOD_SHA" --ood-column-permutation || rc=1
both_arms sft200 "$CAP" ood_sft200 ood_base --suites probe --data-url "$OOD" --items-filename items_probe.jsonl \
  --data-sha256 "$OOD_SHA" --ood-column-permutation || rc=1
push

# --- block 3: B4 v3 (parametric ceiling guard — decision 4's deferred base measurement) ------
both_arms base "$CAP" b4v3_base "" --suites probe --data-url "$B4" --data-sha256 "$B4_SHA" || rc=1
both_arms sft100 "$CAP" b4v3_sft100 b4v3_base --suites probe --data-url "$B4" --data-sha256 "$B4_SHA" || rc=1
both_arms sft200 "$CAP" b4v3_sft200 b4v3_base --suites probe --data-url "$B4" --data-sha256 "$B4_SHA" || rc=1
push

kill "$SERVER_PID" 2>/dev/null || true
wait "$SERVER_PID" 2>/dev/null || true

echo "--- consolidated readback (pass rate + to=self reasoning tokens, per arm) ---"
python3 - "$RESULTS" <<'PYEOF'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for path in sorted(root.glob("*/results.json")):
    r = json.loads(path.read_text(encoding="utf-8"))
    s = r.get("reasoning_stats") or {}
    tok = s.get("reasoning_tokens_exact") or {}
    paired = r.get("reasoning_paired_vs_baseline") or {}
    rows.append(
        {
            "arm_dir": path.parent.name,
            "n": r.get("n_scored"),
            "pass": r.get("per_suite_mean"),
            "pass_ci": r.get("per_suite_item_bootstrap_ci95"),
            "delta_vs_base_ci": r.get("paired_delta_ci95_vs_baseline"),
            "delta_vs_base_mean": r.get("paired_delta_mean_vs_baseline"),
            "delta_vs_base_n_items": r.get("paired_delta_n_items"),
            "reasoning_tokens_mean": tok.get("mean"),
            "reasoning_tokens_median": tok.get("median"),
            "stub_share": s.get("stub_share"),
            "pass_by_reasoning_tercile": s.get("pass_rate_by_reasoning_tercile"),
            "truncated": r.get("length_truncated_count"),
            "reasoning_halved_share": paired.get("share_items_reasoning_halved"),
            "pass_delta_when_halved": paired.get("pass_delta_when_reasoning_halved"),
            "pass_delta_when_kept": paired.get("pass_delta_when_reasoning_kept"),
        }
    )
for row in rows:
    print(json.dumps(row, sort_keys=True))
print(f"arms={len(rows)}")
PYEOF
push
echo "eval_sft1 stage complete: results under $RESULTS, pushed to results/eval_sft1 (rc=$rc)"
exit "$rc"
