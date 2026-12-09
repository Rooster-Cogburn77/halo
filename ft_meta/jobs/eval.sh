#!/usr/bin/env bash
# ft-meta final-eval stage (PHASE1_DESIGN.md v2.1 §7; [OP] audit blocker-5 wrapper):
# measure the MERGED submission export and the BASE model in the SAME job under
# identical conditions (F13 §3), 3 seeds, suites dev,fresh,ood_real,canary.
# Base runs first; the submission run consumes base/verdicts.jsonl as its
# --baseline-verdicts (an eval_model_cli.py argument — NOT a vllm serve
# argument) for paired item-bootstrap delta CIs.
#
# Mounted at /outputs/ft_meta/jobs/eval.sh inside the HF Jobs container.
# PREREQS (gated): canary read; template staged; merged export at
# /outputs/runs/submission-merged (V12 parity proven); eval dataset staged.
set -euo pipefail

TEMPLATE=/outputs/ft_meta/muse-glimmer-reasoning-effort.jinja
EVAL_DATA=/outputs/ft_meta/data/eval
# [OP] fix #1: the merged export is PULLED to NVMe — a ~60 GB model is never
# served off the read-only FUSE mount. Results also go to NVMe + a size-verified
# Python-API push; /outputs stays read-only (runner v5).
SUBMISSION=/tmp/runs/submission-merged
SUBMISSION_PREFIX=runs/submission-merged
RESULTS=/tmp/results/final
BUCKET=RoosterCogburn77/halo-ft-meta
MODEL=meta-models/Muse-Glimmer-30B
REVISION=1297fd7dfeac4598948a5d15886968435c81c2b7

mkdir -p "$RESULTS"
if [ ! -f "$TEMPLATE" ]; then
  echo "MISSING chat template at $TEMPLATE — stage it into the bucket first" >&2
  exit 3
fi
# [OP] fix #1: Python-API preflight (imports + roundtrip), then PULL the merged
# export to NVMe with per-file size verification (pull-dir errors when the
# remote prefix is empty — V12 parity must be proven before this stage).
python3 /outputs/ft_meta/pipeline/bucket_io.py preflight --bucket "$BUCKET"
python3 /outputs/ft_meta/pipeline/bucket_io.py pull-dir --prefix "$SUBMISSION_PREFIX" --local "$SUBMISSION" --bucket "$BUCKET"

wait_healthy() {
  local pid="$1" log="$2" i
  for i in $(seq 1 240); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "healthy after ~$((i * 10))s"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "vLLM died during startup; last 60 log lines:" >&2
      tail -60 "$log" >&2
      return 1
    fi
    sleep 10
  done
  echo "vLLM never became healthy; last 60 log lines:" >&2
  tail -60 "$log" >&2
  return 1
}

# serve_and_eval <arm> <out_dir> <model_arg> <baseline_verdicts_or_empty> [extra vllm serve args...]
serve_and_eval() {
  local arm="$1" out="$2" model_arg="$3" baseline="$4"
  shift 4
  mkdir -p "$out"
  vllm serve "$model_arg" "$@" \
    --chat-template "$TEMPLATE" \
    --reasoning-parser muse_glimmer \
    --tool-call-parser muse_glimmer \
    --served-model-name "$arm" \
    --max-model-len 8192 \
    >"$out/vllm.log" 2>&1 &
  local pid=$!
  wait_healthy "$pid" "$out/vllm.log"
  local cli=(
    --base-url http://127.0.0.1:8000/v1
    --arm "$arm"
    --data-url "$EVAL_DATA"
    --suites dev,fresh,ood_real,canary
    --seeds 42,137,2026
    --temperature 0.7
    --top-k 20
    --ood-column-permutation  # [OP] decision 3 / design §17: ood_real rows ONLY — one consistent column permutation across all rows (Spider table-level column-order insensitivity); parametric bands stay positional; base + submission re-scored in this same job
    --out-dir "$out"
  )
  if [ -n "$baseline" ]; then
    cli+=(--baseline-verdicts "$baseline")
  fi
  local rc=0
  python3 /outputs/ft_meta/pipeline/eval_model_cli.py "${cli[@]}" || rc=$?
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  return "$rc"
}

# Base first (the paired-delta baseline), then the merged submission. Per-arm rc
# captured; the push ALWAYS runs so completed arms survive a partial failure
# ([OP] fix #1).
rc=0
serve_and_eval base "$RESULTS/base" "$MODEL" "" --revision "$REVISION" || rc=$?
serve_and_eval submission "$RESULTS/submission" "$SUBMISSION" "$RESULTS/base/verdicts.jsonl" || rc=$?

if ! python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix results/final --bucket "$BUCKET"; then
  echo "BUCKET PUSH FAILED — /tmp results die with the container; investigate before any rerun" >&2
  rc=1
fi
echo "eval stage complete: results under $RESULTS, pushed to results/final (rc=$rc)"
exit "$rc"
