#!/usr/bin/env bash
# ft-meta probe stage (PHASE1_DESIGN.md §8; [OP] audit blocker-5 wrapper v3):
# serve BASE on 1x H200 ONCE, then run the locked probe protocol against BOTH
# probe datasets:
#   - parametric band probe (B1/B2/B3 x 40 = 120 items;
#     /outputs/ft_meta/data/probe, items.jsonl, suite "probe")
#   - Spider ood_real slice (50 stratified items;
#     /outputs/ft_meta/data/probe_oodreal, items_probe.jsonl, suite "probe";
#     its sha256 pin is read from the dataset MANIFEST at runtime and enforced)
# Each dataset gets BOTH locked arms (§8): sampled T=0.7 x seeds 42,137 and
# greedy T=0. A server-only job command would run until timeout burning credits
# without ever invoking the client.
#
# Mounted at /outputs/ft_meta/jobs/probe.sh inside the HF Jobs container.
# PREREQS (gated): canary read; chat template staged; both probe datasets staged.
set -euo pipefail

TEMPLATE=/outputs/ft_meta/muse-glimmer-reasoning-effort.jinja
PARAM_DATA=/outputs/ft_meta/data/probe
OOD_DATA=/outputs/ft_meta/data/probe_oodreal
# [AGY-2] FUSE silent-loss hardening (their 61 GB checkpoint incident lost
# 23/28 files at container exit on direct FUSE writes): results go to
# container-local NVMe and upload via the HF API at the end; /outputs is
# mounted read-only.
RESULTS=/tmp/results/probe
BUCKET=RoosterCogburn77/halo-ft-meta
MODEL=meta-models/Muse-Glimmer-30B
REVISION=1297fd7dfeac4598948a5d15886968435c81c2b7

mkdir -p "$RESULTS"
if [ ! -f "$TEMPLATE" ]; then
  echo "MISSING chat template at $TEMPLATE — stage it into the bucket first (reproduce.sh step 0)" >&2
  exit 3
fi
for f in "$PARAM_DATA/items.jsonl" "$PARAM_DATA/MANIFEST.json" \
         "$OOD_DATA/items_probe.jsonl" "$OOD_DATA/MANIFEST.json"; do
  if [ ! -f "$f" ]; then
    echo "MISSING probe dataset file: $f" >&2
    exit 3
  fi
done
# [OP] fix #1: Python-API preflight (imports + one-file roundtrip + delete).
# NOT `command -v hf` — the in-image status of the `hf buckets sync`
# subcommand is UNKNOWN and a binary-existence check cannot detect it; a
# post-run failure there would throw away the /tmp results.
python3 /outputs/ft_meta/pipeline/bucket_io.py preflight --bucket "$BUCKET"
OOD_PROBE_SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['probe_sha256'])" "$OOD_DATA/MANIFEST.json")
# [OP] pre-probe fix #4: enforce the parametric dataset's pin too.
PARAM_SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['dataset_sha256'])" "$PARAM_DATA/MANIFEST.json")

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
  --max-tokens 4096)  # [OP] pre-probe fix #1: reasoning strength defaults to HIGH; a 2048 cap truncates inside to=self on SQL answers

rc=0
# Parametric bands: sampled arm, then greedy arm (sha enforced).
"${CLI[@]}" --data-url "$PARAM_DATA" --data-sha256 "$PARAM_SHA" --seeds 42,137 --temperature 0.7 --top-k 20 \
  --out-dir "$RESULTS/param_sampled" || rc=$?
"${CLI[@]}" --data-url "$PARAM_DATA" --data-sha256 "$PARAM_SHA" --temperature 0 --seeds 42 \
  --out-dir "$RESULTS/param_greedy" || rc=$?
# Spider ood_real slice: sampled arm, then greedy arm (sha enforced).
"${CLI[@]}" --data-url "$OOD_DATA" --items-filename items_probe.jsonl \
  --data-sha256 "$OOD_PROBE_SHA" --seeds 42,137 --temperature 0.7 --top-k 20 \
  --out-dir "$RESULTS/oodreal_sampled" || rc=$?
"${CLI[@]}" --data-url "$OOD_DATA" --items-filename items_probe.jsonl \
  --data-sha256 "$OOD_PROBE_SHA" --temperature 0 --seeds 42 \
  --out-dir "$RESULTS/oodreal_greedy" || rc=$?

# Synchronous Python-API upload + per-file size verification ([OP] fix #1:
# ALWAYS push — completed arms survive a later arm's failure; no FUSE writes).
if ! python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix results/probe --bucket "$BUCKET"; then
  echo "BUCKET PUSH FAILED — /tmp results die with the container; investigate before any rerun" >&2
  rc=1
fi
echo "probe stage complete: results under $RESULTS, pushed to results/probe (rc=$rc)"
exit "$rc"
