#!/usr/bin/env bash
# ft-meta B4 v2 recalibration probe ([OP] decision 1, design §17; ~$0.90 h200):
# serve BASE on 1x H200 ONCE, run the v2 complexity-upgraded slice (fanout
# traps, 3-table CTE+window pipelines, temporal logic, relational division,
# pairwise self-joins, tie-order-fixed setops) in both locked arms (sampled
# T=0.7 seeds 42,137; greedy T=0), ALWAYS push results via the Python bucket
# API (size-verified; completed arms survive a partial failure), then readback
# and exit. Parametric-only — ood_real is unchanged (0.74 baseline on record);
# the §17 column-permutation amendment is NOT applied here (parametric bands
# stay positional; the amendment rides the final eval job).
#
# Mounted at /outputs/ft_meta/jobs/b4cal_v2.sh inside the HF Jobs container.
# PREREQS (gated): template staged; v2 dataset staged to
# /outputs/ft_meta/data/probe_b4_v2 (seed 505, sha 9aac2d6d...4634d).
set -euo pipefail

TEMPLATE=/outputs/ft_meta/muse-glimmer-reasoning-effort.jinja
DATA=/outputs/ft_meta/data/probe_b4_v2
RESULTS=/tmp/results/b4cal_v2
BUCKET=RoosterCogburn77/halo-ft-meta
MODEL=meta-models/Muse-Glimmer-30B
REVISION=1297fd7dfeac4598948a5d15886968435c81c2b7

mkdir -p "$RESULTS"
if [ ! -f "$TEMPLATE" ]; then
  echo "MISSING chat template at $TEMPLATE — stage it into the bucket first" >&2
  exit 3
fi
if [ ! -f "$DATA/items.jsonl" ] || [ ! -f "$DATA/MANIFEST.json" ]; then
  echo "MISSING B4 v2 dataset at $DATA (items.jsonl + MANIFEST.json)" >&2
  exit 3
fi
# [OP] fix #1: Python-API preflight (imports + one-file roundtrip) — never the
# shell `hf buckets sync` (in-image subcommand status UNKNOWN).
python3 /outputs/ft_meta/pipeline/bucket_io.py preflight --bucket "$BUCKET"

B4_SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['dataset_sha256'])" "$DATA/MANIFEST.json")

vllm serve "$MODEL" \
  --revision "$REVISION" \
  --chat-template "$TEMPLATE" \
  --reasoning-parser muse_glimmer \
  --tool-call-parser muse_glimmer \
  --served-model-name base \
  --max-model-len 8192 \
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
    exit 1
  fi
  sleep 10
done
if [ "$healthy" -ne 1 ]; then
  echo "vLLM never became healthy; last 60 log lines:" >&2
  tail -60 "$RESULTS/vllm.log" >&2
  exit 1
fi

CLI=(python3 /outputs/ft_meta/pipeline/eval_model_cli.py
  --base-url http://127.0.0.1:8000/v1
  --arm base
  --suites probe
  --max-tokens 4096)  # reasoning strength defaults to HIGH; 2048 truncates ([OP] fix #1 round 3)

rc=0
"${CLI[@]}" --data-url "$DATA" --data-sha256 "$B4_SHA" --seeds 42,137 --temperature 0.7 --top-k 20 \
  --out-dir "$RESULTS/b4_sampled" || rc=$?
"${CLI[@]}" --data-url "$DATA" --data-sha256 "$B4_SHA" --temperature 0 --seeds 42 \
  --out-dir "$RESULTS/b4_greedy" || rc=$?

# ALWAYS push — completed arms survive a partial failure ([OP] fix #1).
if ! python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix results/b4cal_v2 --bucket "$BUCKET"; then
  echo "BUCKET PUSH FAILED — /tmp results die with the container; investigate before any rerun" >&2
  rc=1
fi
echo "b4cal_v2 stage complete: results under $RESULTS, pushed to results/b4cal_v2 (rc=$rc)"
exit "$rc"
