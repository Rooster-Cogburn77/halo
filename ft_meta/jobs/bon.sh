#!/usr/bin/env bash
# ft-meta Stage-2 — Base-Arm Best-of-N ([OP] pivot, Dec 6; design §23).
#
# The synthetic-plan SFT is dropped (paired eval: no BIRD gain, a significant regression on the
# parametric guard, to=self collapsed to a canned plan). Stage-2 samples from the BASE model and
# Stage-3 trains offline GRPO directly on the base. One serve job on 1x H200:
#
#   preflight -> verify the staged prompt set against its MANIFEST -> resume a checkpoint if one exists
#   -> serve BASE at --max-model-len 16384 (no LoRA)
#   -> bon_sample.py: N=8 at --max-tokens 8192 (base showed 0 truncations in 180 BIRD calls there),
#      the locked verifier on sha256-verified databases, COMPLETE + MIXED groups only,
#      a rolling checkpoint (pushed every 10 minutes) and a wall budget
#   -> push the offline-GRPO dataset + results -> readback.
#
# Money guards: no new sample starts after BUDGET_SECS; a job that dies resumes from the pushed
# checkpoint and makes only the missing calls. Incomplete groups are dropped, never written.
#
# Mounted at /outputs/ft_meta/jobs/bon.sh inside the HF Jobs container (SERVE image).
# PREREQS (gated): template staged; the prompt set staged by pipeline/select_bon_prompts.py:
#   BON_SET=1  data/stage3/prompts   (items_bon_base.jsonl)   the Dec 7 run, 400 prompts  COMPLETE
#   BON_SET=2  data/stage3/prompts2  (items_bon_base2.jsonl)  the top-up,   462 prompts  ([OP] GO, Dec 7)
# Each set has its own prompt prefix, checkpoint, results prefix and dataset file, so a top-up ADDS a
# dataset and never overwrites an earlier one. Merging the sets is a separate offline step.
set -euo pipefail

TEMPLATE=/outputs/ft_meta/muse-glimmer-reasoning-effort.jinja
BUCKET=RoosterCogburn77/halo-ft-meta
MODEL=meta-models/Muse-Glimmer-30B
REVISION=1297fd7dfeac4598948a5d15886968435c81c2b7
CAP=8192
WORKERS=32            # MEASURED on set 1 (job 6b16491edccc34da945c9a56): 3,200 samples in 3,520 s = 1.10 s
                      # per sample, against the eval's 2.8 s/call at 16 workers
BUDGET_SECS=7200      # 2 h of sampling: inside the 150 m job timeout with time to start, drain, score, push
PUSH_EVERY=600

# BON_SET selects the prompt set (the runner passes it with --bon-set; see the header).
BON_SET="${BON_SET:-1}"
case "$BON_SET" in
  1) PROMPTS=/outputs/ft_meta/data/stage3/prompts; ITEMS_NAME=items_bon_base.jsonl
     RESULTS=/tmp/results/stage2_bon; RESULTS_PREFIX=results/stage2_bon; DATASET=offline_grpo_mixed.jsonl ;;
  2) PROMPTS=/outputs/ft_meta/data/stage3/prompts2; ITEMS_NAME=items_bon_base2.jsonl
     RESULTS=/tmp/results/stage2_bon2; RESULTS_PREFIX=results/stage2_bon2; DATASET=offline_grpo_mixed_set2.jsonl ;;
  *) echo "REFUSING: BON_SET must be 1 or 2 (got '$BON_SET')" >&2; exit 3 ;;
esac
ITEMS=$PROMPTS/$ITEMS_NAME
STAGE3_OUT=/tmp/stage3_out
CKPT_DIR=$RESULTS/checkpoint

for f in "$TEMPLATE" "$ITEMS" "$PROMPTS/MANIFEST.json"; do
  if [ ! -f "$f" ]; then
    echo "MISSING prereq: $f" >&2
    exit 3
  fi
done
if [ ! -d "$PROMPTS/dbs" ]; then
  echo "MISSING prereq: $PROMPTS/dbs" >&2
  exit 3
fi
mkdir -p "$RESULTS" "$STAGE3_OUT" "$CKPT_DIR"

# The prompt file must be byte-identical to what was selected (the databases are verified by the sampler).
python3 - "$ITEMS" "$PROMPTS/MANIFEST.json" <<'PYEOF'
import hashlib
import json
import os
import sys

items, manifest = sys.argv[1], sys.argv[2]
want = json.load(open(manifest, encoding="utf-8"))["files"][os.path.basename(items)]
got = hashlib.sha256(open(items, "rb").read()).hexdigest()
if got != want:
    raise SystemExit(f"PROMPT SET sha256 MISMATCH: staged {got[:16]} != MANIFEST {want[:16]}")
print(f"prompt set verified: {os.path.basename(items)} sha256 {got[:16]} == MANIFEST")
PYEOF

# [OP] fix #1: Python-API preflight (imports + one-file roundtrip).
python3 /outputs/ft_meta/pipeline/bucket_io.py preflight --bucket "$BUCKET"

# A previous run's checkpoint, if any: the sampler then makes only the missing calls.
if python3 /outputs/ft_meta/pipeline/bucket_io.py pull-dir --prefix "$RESULTS_PREFIX/checkpoint" --local "$CKPT_DIR" --bucket "$BUCKET"; then
  echo "checkpoint resumed: $(wc -l < "$CKPT_DIR/completions.jsonl" 2>/dev/null || echo 0) finished samples"
else
  echo "no checkpoint to resume (fresh run)"
fi

vllm serve "$MODEL" \
  --revision "$REVISION" \
  --chat-template "$TEMPLATE" \
  --reasoning-parser muse_glimmer \
  --tool-call-parser muse_glimmer \
  --served-model-name base \
  --max-model-len 16384 \
  >"$RESULTS/vllm.log" 2>&1 &
SERVER_PID=$!
PUSHER_PID=""
cleanup() {
  [ -n "$PUSHER_PID" ] && kill "$PUSHER_PID" 2>/dev/null || true
  kill "$SERVER_PID" 2>/dev/null || true
  [ -n "$PUSHER_PID" ] && wait "$PUSHER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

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
    python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix "$RESULTS_PREFIX" --bucket "$BUCKET" || true
    exit 1
  fi
  sleep 10
done
if [ "$healthy" -ne 1 ]; then
  echo "vLLM never became healthy; last 60 log lines:" >&2
  tail -60 "$RESULTS/vllm.log" >&2
  python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix "$RESULTS_PREFIX" --bucket "$BUCKET" || true
  exit 1
fi

# The rolling checkpoint leaves the container every PUSH_EVERY seconds (nothing to push yet is fine).
(
  while true; do
    sleep "$PUSH_EVERY"
    python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$CKPT_DIR" --prefix "$RESULTS_PREFIX/checkpoint" --bucket "$BUCKET" >/dev/null 2>&1 \
      || echo "checkpoint push did not run yet (no finished samples, or a transient failure)" >&2
  done
) &
PUSHER_PID=$!

echo "sampling: N=8 at max_tokens $CAP, $WORKERS workers, wall budget ${BUDGET_SECS}s"
rc=0
python3 /outputs/ft_meta/pipeline/bon_sample.py \
  --base-url http://127.0.0.1:8000/v1 \
  --arm base \
  --items "$ITEMS" \
  --items-dbs "$PROMPTS/dbs" \
  --n-samples 8 \
  --max-tokens "$CAP" \
  --workers "$WORKERS" \
  --logprobs \
  --checkpoint "$CKPT_DIR/completions.jsonl" \
  --wall-budget-secs "$BUDGET_SECS" \
  --out "$STAGE3_OUT/$DATASET" \
  --report "$RESULTS/bon_report.json" || rc=$?
echo "bon_sample rc=$rc"

kill "$PUSHER_PID" 2>/dev/null || true
wait "$PUSHER_PID" 2>/dev/null || true  # the pusher subshell only; the server is still serving
PUSHER_PID=""
kill "$SERVER_PID" 2>/dev/null || true
wait "$SERVER_PID" 2>/dev/null || true

# ALWAYS push — a partial dataset survives a failure ([OP] fix #1).
push_rc=0
python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$CKPT_DIR" --prefix "$RESULTS_PREFIX/checkpoint" --bucket "$BUCKET" || { echo "CHECKPOINT PUSH FAILED" >&2; push_rc=1; }
if [ -s "$STAGE3_OUT/$DATASET" ]; then
  python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$STAGE3_OUT" --prefix data/stage3 --bucket "$BUCKET" || { echo "DATASET PUSH FAILED — /tmp results die with the container" >&2; push_rc=1; }
else
  echo "NO MIXED GROUPS PRODUCED — nothing to push to data/stage3" >&2
fi
python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix "$RESULTS_PREFIX" --bucket "$BUCKET" || { echo "RESULTS PUSH FAILED" >&2; push_rc=1; }

echo "--- readback ---"
if [ -f "$RESULTS/bon_report.json" ]; then
  python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); print(json.dumps({k: r.get(k) for k in ("n_items","n_mixed_groups","yield_pct","passes_histogram","invalid_samples_by_reason","resumed_from_checkpoint","sampling_wall_secs","kept_samples_reasoning_chars","kept_samples_completion_tokens","kept_samples_mean_nll")}, sort_keys=True))' "$RESULTS/bon_report.json"
fi
ls -la "$STAGE3_OUT" 2>/dev/null || true
echo "bon stage complete (set $BON_SET): sample rc=$rc, push rc=$push_rc (data/stage3/$DATASET + $RESULTS_PREFIX)"
if [ "$rc" -ne 0 ] || [ "$push_rc" -ne 0 ]; then
  exit 1
fi
exit 0
