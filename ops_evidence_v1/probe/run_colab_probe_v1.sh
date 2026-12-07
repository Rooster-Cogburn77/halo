#!/usr/bin/env bash
# run_colab_probe_v1.sh — v1 learnability suite on one Colab L4 session:
#   v1_verdict_first + v1_analysis_first on probe_v1_120.jsonl, and real_wsl_30 (pinned captures).
# Fixed 2026-12-01 (GLM audit of the silent-loss run): every download is loud and size-verified; the
# session is NEVER stopped before every expected result file is on disk (otherwise it is left running
# for rescue, exit 2); stale results are archived first so they cannot pass for this run's output; and
# real_wsl_30.jsonl is reused and hash-checked instead of being regenerated (pipeline pins 64d184ed…).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
# Ride out transient Colab capacity gaps (HTTP 503 on assign, dropped connections). The CLI's retry is
# EXPONENTIAL: delay = COLAB_CLI_RETRY_BACKOFF * 2**attempt (client.py:304). Keep both small — an earlier
# version here set 10 / 30, which meant single delays up to 4.3 hours (GLM error, corrected 22:55 CT).
# Now: 2 internal retries (10 s, 20 s) per attempt; the outer loop below (8 x 45 s) caps the wait at ~10 min.
export COLAB_CLI_ASSIGN_RETRIES="${COLAB_CLI_ASSIGN_RETRIES:-2}"
export COLAB_CLI_RETRY_BACKOFF="${COLAB_CLI_RETRY_BACKOFF:-10}"
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RES="$BASE/results_v1"
SESSION="halo-probe-v1"
CREATED=0
COLLECTED=0
REAL30="$BASE/real_wsl_30.jsonl"
REAL30_SHA="64d184ed7fc9fd92432ac2b273b372e23d89daf4dff93e3701e3ca5eb7bace78"
EXPECT=(
  v1_verdict_first_summary.json v1_verdict_first_greedy.jsonl v1_verdict_first_n8.jsonl
  v1_analysis_first_summary.json v1_analysis_first_greedy.jsonl v1_analysis_first_n8.jsonl
  real_wsl_30_summary.json real_wsl_30_greedy.jsonl real_wsl_30_n8.jsonl
  MANIFEST.json
)
mkdir -p "$RES"

# 0) Archive stale results so nothing from a previous run can be mistaken for this run's output.
if ls "$RES"/*.json "$RES"/*.jsonl >/dev/null 2>&1; then
  ARCH="$RES/stale_$(date +%Y%m%dT%H%M%S)"
  mkdir -p "$ARCH"
  mv "$RES"/*.json "$RES"/*.jsonl "$ARCH"/ 2>/dev/null || true
  echo "[probe-v1] Archived previous results to $ARCH"
fi

# 1) Reuse the pinned real captures; refuse to run on a different set than the pipeline's eval copy.
if [ ! -s "$REAL30" ]; then
  echo "[probe-v1] ERROR: $REAL30 is missing. Regenerate it deliberately (python3 $BASE/capture_real_wsl.py $REAL30), then re-pin its SHA-256 here and in pipeline/data." >&2
  exit 3
fi
GOT_SHA="$(sha256sum "$REAL30" | cut -d' ' -f1)"
if [ "$GOT_SHA" != "$REAL30_SHA" ]; then
  echo "[probe-v1] ERROR: real_wsl_30.jsonl SHA-256 $GOT_SHA != pinned $REAL30_SHA (refusing to probe a different set than the pipeline evaluates)." >&2
  exit 3
fi
echo "[probe-v1] real_wsl_30.jsonl pinned SHA-256 OK: $GOT_SHA"

c_up() { colab upload -s "$SESSION" "$1" "$2"; }
c_dn() { colab download -s "$SESSION" "$1" "$2"; }   # loud on purpose: no redirect, no || true

verify_file() {  # verify_file <path> <min_bytes>
  if [ -s "$1" ]; then
    local sz
    sz="$(stat -c %s "$1")"
    if [ "$sz" -ge "$2" ]; then echo "[verify] OK   $sz B  $(basename "$1")"; return 0; fi
    echo "[verify] TOO SMALL ($sz B < $2)  $1" >&2
    return 1
  fi
  echo "[verify] MISSING/EMPTY  $1" >&2
  return 1
}

collect() {  # download every expected file and the vLLM log, loudly; succeed only if all are present
  local ok=0 fn
  for fn in "${EXPECT[@]}"; do
    if c_dn "/content/out/$fn" "$RES/$fn"; then
      verify_file "$RES/$fn" 120 || true
    else
      echo "[download] FAILED  $fn" >&2
    fi
  done
  c_dn /content/vllm.log "$RES/vllm.log" || echo "[download] FAILED  vllm.log (non-fatal)" >&2
  for fn in "${EXPECT[@]}"; do [ -s "$RES/$fn" ] && ok=$((ok + 1)); done
  echo "[collect] $ok/${#EXPECT[@]} expected files present under $RES"
  COLLECTED=1
  [ "$ok" -eq "${#EXPECT[@]}" ]
}

cleanup() {
  if [ "$CREATED" -eq 1 ]; then
    if [ "$COLLECTED" -eq 0 ]; then collect || true; fi
    local ok=0 fn
    for fn in "${EXPECT[@]}"; do [ -s "$RES/$fn" ] && ok=$((ok + 1)); done
    if [ "$ok" -eq "${#EXPECT[@]}" ]; then
      echo "[cleanup] All $ok result files are on disk. Stopping $SESSION..."
      colab stop -s "$SESSION" || true
    else
      echo "[cleanup] RESULTS INCOMPLETE ($ok/${#EXPECT[@]}) — leaving $SESSION RUNNING; nothing is destroyed." >&2
      echo "[cleanup] Rescue:  colab ls -s $SESSION /content/out" >&2
      echo "[cleanup]          colab download -s $SESSION /content/out/<file> $RES/<file>" >&2
      echo "[cleanup] Done:    colab stop -s $SESSION" >&2
      colab sessions || true
      colab usage || true
      exit 2
    fi
  fi
  echo "[cleanup] colab sessions:"
  colab sessions || true
  echo "[cleanup] colab usage:"
  colab usage || true
}
trap cleanup EXIT

echo "[probe-v1] Pre-run colab usage:"
colab usage
# Colab capacity is volatile (Dec 1 evening: L4 503s, then dropped connections on the CLI's own
# reconcile retry, which it treats as fatal). Outer loop: try L4 four times, then A100 four times.
# vLLM on the 4B model fits either (bf16 needs >= Ampere, so no T4).
GPU=""
NEWLOG="$RES/session_new.log"
: > "$NEWLOG"
for attempt in 1 2 3 4 5 6 7 8; do
  want=L4
  if [ "$attempt" -gt 4 ]; then want=A100; fi
  echo "[probe-v1] Assign attempt $attempt/8 (--gpu $want)..."
  if colab new -s "$SESSION" --gpu "$want" >> "$NEWLOG" 2>&1; then
    GPU="$want"
    break
  fi
  echo "[probe-v1]   attempt $attempt failed (last line: $(tail -n 1 "$NEWLOG" 2>/dev/null || echo '?'))"
  sleep 45
done
if [ -z "$GPU" ]; then
  echo "[probe-v1] ERROR: no L4 or A100 assignment after 8 attempts (~6 min). Full log: $NEWLOG" >&2
  exit 4
fi
CREATED=1
echo "[probe-v1] Assigned GPU: $GPU"
colab status -s "$SESSION"
colab usage

echo "[probe-v1] Uploading ops_probe_v1.py, probe_v1_120.jsonl, real_wsl_30.jsonl..."
c_up "$BASE/ops_probe_v1.py" /content/ops_probe_v1.py
c_up "$BASE/probe_v1_120.jsonl" /content/probe_v1_120.jsonl
c_up "$REAL30" /content/real_wsl_30.jsonl

echo "[probe-v1] Running remote vLLM + 3-probe suite (verdict_first, analysis_first, real_wsl_30)..."
if colab exec -s "$SESSION" --timeout 1200 -f "$BASE/remote_driver_v1.py"; then
  echo "[probe-v1] Remote eval finished."
else
  rc=$?
  echo "[probe-v1] Remote exec FAILED (rc=$rc) — collecting partial results; the session stays up." >&2
fi
collect || true
echo "[probe-v1] Results on disk:"
ls -la "$RES"
