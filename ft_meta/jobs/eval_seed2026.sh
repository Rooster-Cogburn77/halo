#!/usr/bin/env bash
# ft-meta — the third seed (the lead seat's dispatch of Dec 8): seed 2026, sampled, BASE vs grpo_ep2
# (runs/stage3/checkpoint-154) on BIRD dev / Spider ood_real / B4 v3, under the eval_grpo serve line byte for byte — so
# seeds 42 and 137 (eval_grpo, job 6b174437d4e4160c761ddf1d) plus 2026 make the competition's three seeds.
# Then, on the same warm server, a live check of how vLLM 0.32.0 takes a LoRA adapter: a LOCAL directory under a
# judge-style name, a Hub repo id, and an absolute path that does not exist (pipeline/lora_serve_probe.py).
#
# One addition to eval_grpo's environment: VLLM_ALLOW_RUNTIME_LORA_UPDATING=True. It only makes the server expose
# POST /v1/load_lora_adapter (vllm/entrypoints/serve/lora/api_router.py:30 in 0.32.0) and changes no generation
# setting. The eval arms run FIRST and are pushed after every block; the live check is informational and cannot fail
# the job. A soft wall budget skips a block that would start after 40 minutes, so the push and the check still run.
#
# Mounted at /outputs/ft_meta/jobs/eval_seed2026.sh inside the HF Jobs container (serve image vllm-0.32.0-1.3.0).
# PREREQS (gated): both Stage-3 epoch checkpoints under runs/stage3; the template and the three eval sets staged.
set -euo pipefail

TEMPLATE=/outputs/ft_meta/muse-glimmer-reasoning-effort.jinja
BIRD=/outputs/ft_meta/data/bird_probe
OOD=/outputs/ft_meta/data/probe_oodreal
B4=/outputs/ft_meta/data/probe_b4_v3
RESULTS=/tmp/results/eval_seed2026
RUNS=/tmp/runs/stage3
BUCKET=RoosterCogburn77/halo-ft-meta
MODEL=meta-models/Muse-Glimmer-30B
REVISION=1297fd7dfeac4598948a5d15886968435c81c2b7
CAP=8192
WORKERS=32
SEED=2026
SOFT_BUDGET_S=2400                  # a block that would start after 40 min is skipped, and said so
HUB_PROBE_ID=RoosterCogburn77/ft-meta-adapter-probe-does-not-exist   # never a local path: vLLM goes to the Hub for it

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

# BOTH epoch adapters, as eval_grpo requires them. sft_adapter_root.py --list names every complete checkpoint-<step>/
# (trainer_state.json committed + adapter payload present), lowest step first. Exactly two are required, and the higher
# one must be the run's final step; the serve line mounts both, exactly as eval_grpo did.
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
if ep2["global_step"] != 154 or ep1["global_step"] != 77:
    raise SystemExit(f"not the shipped run: wanted checkpoint-77 and checkpoint-154, found steps {ep1['global_step']} and {ep2['global_step']}")
print(ep1["adapter_dir"], ep1["global_step"], ep2["adapter_dir"], ep2["global_step"])
PYEOF
then
  echo "Stage-3 needs BOTH complete epoch checkpoints under runs/stage3, at steps 77 and 154 — anything else is the lead seat's call" >&2
  exit 3
fi
read -r EP1_DIR EP1_STEP EP2_DIR EP2_STEP < "$RESULTS/epoch_adapters.txt"
echo "epoch adapters: ep1=$EP1_DIR (step $EP1_STEP) | ep2=$EP2_DIR (step $EP2_STEP)"
du -sh "$EP1_DIR" "$EP2_DIR" 2>/dev/null || true

BIRD_SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['dataset_sha256'])" "$BIRD/MANIFEST.json")
OOD_SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['probe_sha256'])" "$OOD/MANIFEST.json")
B4_SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['dataset_sha256'])" "$B4/MANIFEST.json")

# Base with both LoRA checkpoints mounted: the eval_grpo serve line, byte for byte.
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm serve "$MODEL" \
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
    python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix results/eval_seed2026 --bucket "$BUCKET" || true
    exit 1
  fi
  sleep 10
done
if [ "$healthy" -ne 1 ]; then
  echo "vLLM never became healthy; last 60 log lines:" >&2
  tail -60 "$RESULTS/vllm.log" >&2
  python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix results/eval_seed2026 --bucket "$BUCKET" || true
  exit 1
fi

push() {
  python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix results/eval_seed2026 --bucket "$BUCKET" \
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

# two_arms <cap> <out_prefix> [eval_model_cli args...]: base, then grpo_ep2 paired against it — seed 2026, sampled
# (temperature 0.7, top-p 0.95 by the CLI's default, top-k 20), the locked eval_grpo flags.
two_arms() {
  local cap="$1" prefix="$2"
  shift 2
  local rc=0
  run_arm base "$cap" "${prefix}_base_sampled2026" "" --seeds "$SEED" --temperature 0.7 --top-k 20 "$@" || rc=1
  run_arm grpo_ep2 "$cap" "${prefix}_ep2_sampled2026" "$RESULTS/${prefix}_base_sampled2026/verdicts.jsonl" --seeds "$SEED" --temperature 0.7 --top-k 20 "$@" || rc=1
  return "$rc"
}

rc=0
block() {  # block <prefix> [eval_model_cli args...]
  local prefix="$1"
  shift 1
  if [ "$SECONDS" -gt "$SOFT_BUDGET_S" ]; then
    echo "SOFT WALL BUDGET SPENT ($SECONDS s > $SOFT_BUDGET_S): block $prefix NOT run"
    rc=1
    return 0
  fi
  two_arms "$CAP" "$prefix" "$@" || rc=1
  push
}

# --- block 1: BIRD dev (the calibration set) -----------------------------------------------
block bird --suites bird --data-url "$BIRD" --data-sha256 "$BIRD_SHA"

# --- block 2: Spider ood_real probe (the §17 column-permutation amendment) ------------------
block ood --suites probe --data-url "$OOD" --items-filename items_probe.jsonl --data-sha256 "$OOD_SHA" --ood-column-permutation

# --- block 3: B4 v3 (parametric ceiling guard) ---------------------------------------------
block b4v3 --suites probe --data-url "$B4" --data-sha256 "$B4_SHA"

echo "--- readback (seed 2026, sampled): pass rate with its item-bootstrap CI; grpo_ep2 paired against base ---"
python3 - "$RESULTS" <<'PYEOF'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
print("epoch adapters:", (root / "epoch_adapters.txt").read_text().split())
for path in sorted(root.glob("*_sampled2026/results.json")):
    r = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps({
        "arm_dir": path.parent.name,
        "seeds": r.get("seeds"), "temperature": r.get("temperature"), "n": r.get("n_scored"),
        "pass": r.get("per_suite_mean"), "pass_ci": r.get("per_suite_item_bootstrap_ci95"),
        "delta_vs_base_mean": r.get("paired_delta_mean_vs_baseline"), "delta_vs_base_ci": r.get("paired_delta_ci95_vs_baseline"),
        "truncated": r.get("length_truncated_count"), "http_errors": r.get("http_error_count"),
    }))
PYEOF
push

# --- the live check, on the warm server: how vLLM 0.32.0 takes a LoRA adapter -------------------------------
echo "--- live check: how vLLM 0.32.0 takes a LoRA adapter (informational; cannot fail the job) ---"
probe_rc=0
python3 /outputs/ft_meta/pipeline/lora_serve_probe.py --base-url http://127.0.0.1:8000 --adapter-dir "$EP2_DIR" \
  --reference grpo_ep2 --name ft_meta --hub-id "$HUB_PROBE_ID" --missing-path /tmp/does-not-exist/adapter \
  --out "$RESULTS/lora_serve_probe.json" || probe_rc=$?
echo "LORA_SERVE_PROBE_RC=$probe_rc (informational)"
# vLLM logs a failed Hub download and returns the path as it was (lora/utils.py:374-380): the Hub's own line is the proof.
grep -n -A 12 "Error downloading the HuggingFace model" "$RESULTS/vllm.log" | cut -c1-400 | tail -n 14 > "$RESULTS/vllm_log_lora_probe_excerpt.txt" || true
cat "$RESULTS/vllm_log_lora_probe_excerpt.txt" || true
grep -n -E "LoRA dynamic loading" "$RESULTS/vllm.log" | cut -c1-300 | head -n 2 || true

kill "$SERVER_PID" 2>/dev/null || true
wait "$SERVER_PID" 2>/dev/null || true

push
echo "EVAL_SEED2026_RC=$rc SEED=$SEED WORKERS=$WORKERS CAP=$CAP PROBE_RC=$probe_rc ELAPSED_S=$SECONDS"
ls -la "$RESULTS" 2>/dev/null || true
exit "$rc"
