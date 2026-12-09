#!/usr/bin/env bash
# ft-meta BIRD dev probe ([OP] Path D approval, design §20; ~$0.70-0.90 h200):
# serve BASE on 1x H200 ONCE, run the stratified 60-item BIRD dev-1106 slice
# (challenging 25 / moderate 25 / simple 10, seed 707, sha ee717ab1...99c) in
# both locked arms (sampled T=0.7 seeds 42,137; greedy T=0), ALWAYS push results
# via the Python bucket API (size-verified), then readback and exit.
#
# SERVING DEVIATION (documented, §20): --max-model-len 16384 (NOT 8192) —
# BIRD's real schemas are wide (max prompt 19,004 chars ~ 6.3k tokens est.);
# the model's native context is 131,072 (config max_position_embeddings) and
# 16384 - 4096 completion = 12,288 tokens of prompt headroom covers the worst
# case. Parametric probes stay at 8192.
#
# Mounted at /outputs/ft_meta/jobs/bird_probe.sh inside the HF Jobs container.
# PREREQS (gated): template staged; BIRD dataset staged to
# /outputs/ft_meta/data/bird_probe (items.jsonl + dbs/ + MANIFEST.json).
set -euo pipefail

TEMPLATE=/outputs/ft_meta/muse-glimmer-reasoning-effort.jinja
DATA=/outputs/ft_meta/data/bird_probe
RESULTS=/tmp/results/bird_probe
BUCKET=RoosterCogburn77/halo-ft-meta
MODEL=meta-models/Muse-Glimmer-30B
REVISION=1297fd7dfeac4598948a5d15886968435c81c2b7

mkdir -p "$RESULTS"
if [ ! -f "$TEMPLATE" ]; then
  echo "MISSING chat template at $TEMPLATE — stage it into the bucket first" >&2
  exit 3
fi
if [ ! -f "$DATA/items.jsonl" ] || [ ! -f "$DATA/MANIFEST.json" ]; then
  echo "MISSING BIRD dataset at $DATA (items.jsonl + MANIFEST.json)" >&2
  exit 3
fi
# [OP] fix #1: Python-API preflight (imports + one-file roundtrip) — never the
# shell `hf buckets sync` (in-image subcommand status UNKNOWN).
python3 /outputs/ft_meta/pipeline/bucket_io.py preflight --bucket "$BUCKET"

BIRD_SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['dataset_sha256'])" "$DATA/MANIFEST.json")

vllm serve "$MODEL" \
  --revision "$REVISION" \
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
  --suites bird
  --max-tokens 4096)  # reasoning strength defaults to HIGH; 2048 truncates ([OP] fix #1 round 3)

rc=0
"${CLI[@]}" --data-url "$DATA" --data-sha256 "$BIRD_SHA" --seeds 42,137 --temperature 0.7 --top-k 20 \
  --out-dir "$RESULTS/bird_sampled" || rc=$?
"${CLI[@]}" --data-url "$DATA" --data-sha256 "$BIRD_SHA" --temperature 0 --seeds 42 \
  --out-dir "$RESULTS/bird_greedy" || rc=$?

# ALWAYS push — completed arms survive a partial failure ([OP] fix #1).
if ! python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix results/bird_probe --bucket "$BUCKET"; then
  echo "BUCKET PUSH FAILED — /tmp results die with the container; investigate before any rerun" >&2
  rc=1
fi
echo "bird_probe stage complete: results under $RESULTS, pushed to results/bird_probe (rc=$rc)"
exit "$rc"
