#!/usr/bin/env bash
# ft-meta PAIRED post-GRPO eval ([OP] pivot, Dec 6; GO on Option 2, Dec 7; design §23/§24).
# ONE serve job on 1x H200: the BASE model with BOTH Stage-3 epoch adapters mounted, on the three
# already-staged eval sets, every arm at the SAME 8,192-token generation cap:
#   grpo_ep1 = checkpoint-<steps per epoch>       (the epoch-1 boundary)
#   grpo_ep2 = checkpoint-<2 x steps per epoch>   (the epoch-2 boundary = the run's final step)
# [OP] (Dec 7): base@8192 + ep1@8192 + ep2@8192 in ONE job — pick the strongest BIRD checkpoint without
# regressing B4 v3 or Spider. (Their earlier base readings, 1.000 / 0.986 and 0.820, were at the 4,096 cap;
# this job measures base on every suite at 8,192, which is the comparison that counts.) Epoch-2 drift shows
# directly as ep2 against ep1 on the same items and seeds.
#   bird_probe        60 items  (BIRD dev; the calibration set)      suite "bird"
#   ood_real probe    50 items  (Spider; transfer guard, §17 column-permutation amendment ON)
#   B4 v3             72 items  (parametric ceiling guard)
# `base` is measured in the SAME job under identical conditions (the lane's locked rule) and each adapter
# arm is paired per (item, seed) against it: the item-level pass delta with its CI. (The ep2-vs-ep1 pairing
# is computed offline from the pushed verdicts: the same items, the same seeds.)
#
# THE CAP IS 8,192 FOR EVERY ARM: the paired eval of Dec 6 showed base@8192 = 0.442 / 0.433 on BIRD with 0
# truncations, against 0.400 / 0.367 at the old 4,096 cap. Stage-3 trains on traces sampled at 8,192, so
# serving every arm at 8,192 is the like-for-like comparison.
#
# Every arm reports the reasoning watch (pipeline/reasoning_stats.py, wired into eval_model_cli.py):
# mean/median to=self TOKENS (exact), stub rows, pass rate by reasoning tercile, sample traces, and the
# paired reasoning-length ratio against base.
#
# Mounted at /outputs/ft_meta/jobs/eval_grpo.sh inside the HF Jobs container (SERVE image).
# PREREQS (gated): template + the three datasets staged; Stage-3 pushed runs/stage3 with BOTH complete
# checkpoints (exit 3 otherwise: a partial run is [OP]'s call, not this wrapper's). 18 arms, 1,638 calls.
# Results are pushed after EACH dataset block.
set -euo pipefail

TEMPLATE=/outputs/ft_meta/muse-glimmer-reasoning-effort.jinja
BIRD=/outputs/ft_meta/data/bird_probe
OOD=/outputs/ft_meta/data/probe_oodreal
B4=/outputs/ft_meta/data/probe_b4_v3
RESULTS=/tmp/results/eval_grpo
RUNS=/tmp/runs/stage3
BUCKET=RoosterCogburn77/halo-ft-meta
MODEL=meta-models/Muse-Glimmer-30B
REVISION=1297fd7dfeac4598948a5d15886968435c81c2b7
CAP=8192
# [OP] (Dec 7): 32 workers. All three arms here keep ~1-2k-token to=self reasoning, so the Dec 6 eval's 40 min (mostly 71-token SFT stubs) under-states this job at the CLI's default 16 workers (~60-70 min ~= $5-5.8). The BoN measured 0.98-1.10 s/call at 32 with 0 HTTP errors; multi-LoRA throughput at 32 is UNKNOWN until live.
WORKERS=32

for f in "$TEMPLATE" "$BIRD/items.jsonl" "$BIRD/MANIFEST.json" "$OOD/items_probe.jsonl" "$OOD/MANIFEST.json" \
  "$B4/items.jsonl" "$B4/MANIFEST.json"; do
  if [ ! -f "$f" ]; then
    echo "MISSING prereq: $f" >&2
    exit 3
  fi
done
mkdir -p "$RESULTS" "$RUNS"
# [OP] fix #1: Python-API preflight, then PULL the Stage-3 run to NVMe (size-verified).
python3 /outputs/ft_meta/pipeline/bucket_io.py preflight --bucket "$BUCKET"
python3 /outputs/ft_meta/pipeline/bucket_io.py pull-dir --prefix runs/stage3 --local "$RUNS" --bucket "$BUCKET"

# BOTH epoch adapters. sft_adapter_root.py --list names every complete checkpoint-<step>/ (trainer_state.json
# committed + adapter payload present), lowest step first. Exactly two are required, and the higher one must
# be the run's final step.
python3 /outputs/ft_meta/pipeline/sft_adapter_root.py --run-dir "$RUNS" --list > "$RESULTS/adapters.json" \
  || { echo "no complete Stage-3 checkpoint under runs/stage3" >&2; exit 3; }
if ! python3 - "$RESULTS/adapters.json" > "$RESULTS/epoch_adapters.txt" <<'PYEOF'
import json
import sys

text = open(sys.argv[1], encoding="utf-8").read()
found = json.loads(text.split("FINAL_ADAPTERS:", 1)[1]) if "FINAL_ADAPTERS:" in text else []
if len(found) != 2:
    raise SystemExit(f"need BOTH epoch checkpoints under runs/stage3, found {len(found)}: {[c['checkpoint'] for c in found]}")
ep1, ep2 = found
if ep2["global_step"] != ep2["max_steps"] or ep2["global_step"] <= ep1["global_step"]:
    raise SystemExit(f"the higher checkpoint is not the run's final step: ep1={ep1} ep2={ep2}")
print(ep1["adapter_dir"], ep1["global_step"], ep2["adapter_dir"], ep2["global_step"])
PYEOF
then
  echo "Stage-3 needs BOTH complete epoch checkpoints under runs/stage3 — a partial run is [OP]'s call" >&2
  exit 3
fi
read -r EP1_DIR EP1_STEP EP2_DIR EP2_STEP < "$RESULTS/epoch_adapters.txt"
echo "epoch adapters: ep1=$EP1_DIR (step $EP1_STEP) | ep2=$EP2_DIR (step $EP2_STEP)"
du -sh "$EP1_DIR" "$EP2_DIR" 2>/dev/null || true

BIRD_SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['dataset_sha256'])" "$BIRD/MANIFEST.json")
OOD_SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['probe_sha256'])" "$OOD/MANIFEST.json")
B4_SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['dataset_sha256'])" "$B4/MANIFEST.json")

# Base with BOTH LoRA checkpoints mounted: the serve shape eval_sft1 proved live on this image
# (--max-loras 2: vLLM's default is ONE GPU LoRA slot; two mounted modules would trade it by eviction).
vllm serve "$MODEL" \
  --revision "$REVISION" \
  --enable-lora --max-lora-rank 64 --max-loras 2 \
  --lora-modules "grpo_ep1=$EP1_DIR" "grpo_ep2=$EP2_DIR" \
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
    echo "vLLM died during startup; last 60 log lines:" >&2
    tail -60 "$RESULTS/vllm.log" >&2
    python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix results/eval_grpo --bucket "$BUCKET" || true
    exit 1
  fi
  sleep 10
done
if [ "$healthy" -ne 1 ]; then
  echo "vLLM never became healthy; last 60 log lines:" >&2
  tail -60 "$RESULTS/vllm.log" >&2
  python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix results/eval_grpo --bucket "$BUCKET" || true
  exit 1
fi

push() {
  python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix results/eval_grpo --bucket "$BUCKET" \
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
    --workers "$WORKERS"
  )
  if [ -n "$baseline" ]; then
    cli+=(--baseline-verdicts "$baseline")
  fi
  local t0=$SECONDS rc=0
  "${cli[@]}" "$@" || rc=$?
  echo "arm done: $out rc=$rc in $((SECONDS - t0))s"
  return "$rc"
}

# one_arm <arm> <cap> <out_prefix> <baseline_prefix_or_empty> [eval_model_cli args...]
# sampled (T=0.7, seeds 42,137) then greedy (T=0, seed 42) — the locked probe arms.
one_arm() {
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

# three_arms <cap> <out_prefix> [eval_model_cli args...]: base, then both epoch adapters paired against it.
three_arms() {
  local cap="$1" prefix="$2"
  shift 2
  local rc=0
  one_arm base "$cap" "${prefix}_base" "" "$@" || rc=1
  one_arm grpo_ep1 "$cap" "${prefix}_ep1" "${prefix}_base" "$@" || rc=1
  one_arm grpo_ep2 "$cap" "${prefix}_ep2" "${prefix}_base" "$@" || rc=1
  return "$rc"
}

rc=0
# --- block 1: BIRD dev (the calibration set) -----------------------------------------------
three_arms "$CAP" bird --suites bird --data-url "$BIRD" --data-sha256 "$BIRD_SHA" || rc=1
push

# --- block 2: Spider ood_real probe (transfer guard) --------------------------------------
# The §17 amendment: these rows are labelled suite "probe" inside a MANIFEST whose suite is "ood_real";
# the CLI finds them by corpus identity and refuses a request that matches none.
three_arms "$CAP" ood --suites probe --data-url "$OOD" --items-filename items_probe.jsonl --data-sha256 "$OOD_SHA" --ood-column-permutation || rc=1
push

# --- block 3: B4 v3 (parametric ceiling guard) ---------------------------------------------
three_arms "$CAP" b4v3 --suites probe --data-url "$B4" --data-sha256 "$B4_SHA" || rc=1
push

kill "$SERVER_PID" 2>/dev/null || true
wait "$SERVER_PID" 2>/dev/null || true

echo "--- consolidated readback (pass rate + to=self reasoning tokens, per arm) ---"
python3 - "$RESULTS" <<'PYEOF'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
print("epoch adapters:", (root / "epoch_adapters.txt").read_text().split())
for path in sorted(root.glob("*/results.json")):
    r = json.loads(path.read_text(encoding="utf-8"))
    s = r.get("reasoning_stats") or {}
    tok = s.get("reasoning_tokens_exact") or {}
    paired = r.get("reasoning_paired_vs_baseline") or {}
    print(json.dumps({
        "arm_dir": path.parent.name,
        "n": r.get("n_scored"),
        "pass": r.get("per_suite_mean"),
        "pass_ci": r.get("per_suite_item_bootstrap_ci95"),
        "delta_vs_base_mean": r.get("paired_delta_mean_vs_baseline"),
        "delta_vs_base_ci": r.get("paired_delta_ci95_vs_baseline"),
        "delta_vs_base_n_items": r.get("paired_delta_n_items"),
        "reasoning_tokens_mean": tok.get("mean"),
        "reasoning_tokens_median": tok.get("median"),
        "stub_share": s.get("stub_share"),
        "truncated": r.get("length_truncated_count"),
        "reasoning_ratio_median": (paired.get("reasoning_length_ratio_arm_over_base") or {}).get("median"),
        "pass_delta_when_halved": paired.get("pass_delta_when_reasoning_halved"),
    }, sort_keys=True))
print(f"arms={len(list(root.glob('*/results.json')))} (expect 18)")
PYEOF
push
echo "eval_grpo stage complete: results under $RESULTS, pushed to results/eval_grpo (rc=$rc)"
exit "$rc"
