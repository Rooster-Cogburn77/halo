#!/usr/bin/env bash
# opt-meta: the official benchmark for muse-glimmer-30b-sft-lora-1gpu on ONE HF Jobs h200 —
# the 3-repeat full-compare over every sweep point (the batch:max probes run on the base) and
# the cold measure, head d3cbc5f9 against base 2e91de0e, then a verified bucket push.
#
# Lane invariants (halo-competition/ROADMAP.md): HF_HOME and every result stay on the
# container's own disk under /tmp; results leave only through HfApi.sync_bucket with a
# per-file size check; nothing is written through a FUSE mount. The code arrives as one git
# bundle holding the whole history, so base and head come from one object store on one host —
# the measurement never mixes hosts — and the job needs neither GitHub nor git credentials.
# The image carries its own, older Halo; every import below must resolve to the checkout.
set -euo pipefail

: "${OPT_META_BUCKET:?the private results bucket}"
: "${HF_TOKEN:?the hub token the job receives}"
ROW=muse-glimmer-30b-sft-lora-1gpu
BASE=2e91de0e3aab1387d608845ecc3ec119c7924775
HEAD=d3cbc5f9a88787bc99021ef0576645de6302a26d
PREFIX="${OPT_META_PREFIX:-compare_d3cbc5f9}"
ROOT=/tmp/refroot
OUT="$ROOT/results/$ROW"
JOB=/tmp/job
mkdir -p "$ROOT" "$JOB" "$OUT"
export HF_HOME=/tmp/hf PYTHONUNBUFFERED=1
# No bytecode anywhere. compare.py compiles none of its own (sys.dont_write_bytecode) so that
# the head and the base import alike; the checks below run before it and must not seed .pyc
# into the head tree. The caches stay on this disk, never in the image or under a home the
# image owns.
export PYTHONDONTWRITEBYTECODE=1
export HALO_DATA_ROOT=/tmp/halo_data TRITON_CACHE_DIR=/tmp/triton TORCHINDUCTOR_CACHE_DIR=/tmp/inductor
echo "JOB_START $(date -u +%FT%TZ) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

# --- bucket I/O: the image's own huggingface_hub, sync_bucket plus a per-file size check ---
cat > "$JOB/bucket_io.py" <<'PY'
"""sync_bucket between this job's disk and the lane's private bucket, sizes verified."""
import json
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

BUCKET = os.environ["OPT_META_BUCKET"]


def local_map(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p.stat().st_size for p in root.rglob("*") if p.is_file()}


def remote_map(api, prefix: str) -> dict:
    head, out = prefix.strip("/") + "/", {}
    for item in api.list_bucket_tree(BUCKET, prefix=prefix.strip("/"), recursive=True):
        if getattr(item, "type", "") != "file":
            continue
        full = str(getattr(item, "path", "")).lstrip("/")
        if full.startswith(head):
            out[full[len(head):]] = int(getattr(item, "size", -1))
    return out


def main() -> int:
    command, local, prefix = sys.argv[1], Path(sys.argv[2]), sys.argv[3].strip("/")
    api = HfApi(token=os.environ["HF_TOKEN"])
    if command == "push":
        api.sync_bucket(str(local), f"hf://buckets/{BUCKET}/{prefix}", quiet=True)
        here, there = local_map(local), remote_map(api, prefix)
        wrong = sorted(name for name, size in here.items() if there.get(name) != size)
        print(
            ("BUCKET_PUSH_OK " if not wrong else "BUCKET_PUSH_MISMATCH ")
            + json.dumps({"prefix": prefix, "files": len(here), "bytes": sum(here.values()), "wrong": wrong[:20]}),
            flush=True,
        )
        return 0 if not wrong else 4
    if command == "pull":
        local.mkdir(parents=True, exist_ok=True)
        api.sync_bucket(f"hf://buckets/{BUCKET}/{prefix}", str(local), quiet=True)
        print("BUCKET_PULL_OK " + json.dumps({"prefix": prefix, "files": len(local_map(local))}), flush=True)
        return 0
    raise SystemExit(f"unknown command {command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
PY
pull() { python3 "$JOB/bucket_io.py" pull "$@"; }
push() { python3 "$JOB/bucket_io.py" push "$@"; }

# --- 1. the code: one bundle, both commits, from one object store ---
pull "$JOB/inputs" "$PREFIX/inputs"
rm -rf /tmp/halo /tmp/halo-base
git clone -q "$JOB/inputs/opt_meta.bundle" /tmp/halo
git -C /tmp/halo checkout -q --detach "$HEAD"
[ "$(git -C /tmp/halo rev-parse HEAD)" = "$HEAD" ]
git -C /tmp/halo cat-file -e "$BASE^{commit}"
[ -z "$(git -C /tmp/halo status --porcelain)" ]
git -C /tmp/halo diff --quiet "$BASE" "$HEAD" -- scripts/benchmarks/reference/
git clone -q --no-hardlinks /tmp/halo /tmp/halo-base
git -C /tmp/halo-base checkout -q --detach "$BASE"
rm -rf "$JOB/inputs"   # the bundle is 74 MB and already cloned; it must not ride along in every push
export PYTHONPATH=/tmp/halo
cd /tmp/halo
python3 - <<'PY'
import transformers
from transformers.models import muse_glimmer

import halo.models.families.muse_glimmer as family

assert family.__file__.startswith("/tmp/halo/"), family.__file__
assert not muse_glimmer.__file__.startswith(("/tmp/halo/", "/workspace/")), muse_glimmer.__file__
print("SOURCE_OK", family.__file__, "| transformers", transformers.__version__, flush=True)
PY
[ -z "$(git -C /tmp/halo status --porcelain)" ]
echo "CODE_READY head=$HEAD base=$BASE"

# --- 2. the compare: 3 repeats, every point. A background watcher prints progress every 5 min
#        and pushes the record every 30 min — no oftener, to keep its I/O out of measured steps.
#        It stops on a flag file rather than a signal, so nothing outlives the script. The compare
#        itself runs under `wait`, so a TERM is answered at once and the EXIT trap flushes what
#        exists; the push at the very end is the verified one ---
progress() {
  local started
  started=$(grep -cE '/results/[^ ]*/(base|head)-[0-9]+$' "$JOB/compare_run.log" 2>/dev/null || true)
  echo "PROGRESS $(date -u +%FT%TZ) measured_launches_started=${started:-0}/60 $(grep ' in /tmp/refroot/results/' "$JOB/compare_run.log" 2>/dev/null | tail -n 1 | cut -c1-170)"
}
( tick=0
  while [ ! -f "$JOB/stop_watcher" ]; do
    sleep 5
    tick=$((tick + 5))
    if [ $((tick % 300)) -eq 0 ]; then progress; fi
    if [ $((tick % 1800)) -eq 0 ]; then
      push "$OUT" "$PREFIX/results/$ROW" || true
      push "$JOB" "$PREFIX/logs" || true
    fi
  done ) &
UPLOADER=$!
COMPARE_PID=""
DONE_PUSH=0
stop_watcher() {
  touch "$JOB/stop_watcher"
  wait "$UPLOADER" 2>/dev/null || true
}
final_push() {
  # Best effort when the script is dying; the verified push at the end sets DONE_PUSH first.
  if [ "${DONE_PUSH:-0}" -eq 1 ]; then
    return 0
  fi
  stop_watcher
  [ -n "$COMPARE_PID" ] && kill "$COMPARE_PID" 2>/dev/null || true
  push "$OUT" "$PREFIX/results/$ROW" || true
  push "$JOB" "$PREFIX/logs" || true
}
trap final_push EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP

echo "COMPARE_START $(date -u +%FT%TZ)"
: > "$JOB/compare_run.log"
set +e
python3 scripts/benchmarks/reference/compare.py run "$ROW" --base "$BASE" --repeats 3 --root "$ROOT" --out "$OUT" > "$JOB/compare_run.log" 2>&1 &
COMPARE_PID=$!
wait "$COMPARE_PID"
RC=$?
set -e
COMPARE_PID=""
progress
echo "COMPARE_RC $RC $(date -u +%FT%TZ)"
tail -n 60 "$JOB/compare_run.log" | tr '\r' '\n' | grep -v '^\s*$' | tail -n 40 || true
python3 scripts/benchmarks/reference/compare.py report "$OUT" > "$JOB/compare_report.txt" 2>&1 || true
cat "$JOB/compare_report.txt" || true
[ -f "$OUT/result.json" ] && cp "$OUT/result.json" "$JOB/result.json"

# --- 3. the cold measure: a fresh hub cache, data root and compiler cache per side ---
run_cold() {
  local side="$1" tree="$2"
  local root="/tmp/cold_${side}_root" hf="/tmp/cold_${side}_hf"
  rm -rf "$root" "$hf"
  mkdir -p "$root" "$hf"
  echo "=== COLD MEASURE $side ($tree) $(date -u +%FT%TZ) ==="
  local t0
  t0=$(date +%s)
  (
    cd "$tree" && HF_HOME="$hf" HALO_DATA_ROOT="$root/halo_data" TRITON_CACHE_DIR="$root/triton" \
      TORCHINDUCTOR_CACHE_DIR="$root/inductor" PYTHONPATH="$tree" \
      python3 scripts/benchmarks/reference/compare.py measure "$ROW" --point 4096x1 --root "$root"
  ) > "$JOB/cold_${side}.log" 2>&1
  COLD_WALL=$(( $(date +%s) - t0 ))
  echo "COLD_WALL_SECONDS $side $COLD_WALL"
  tail -n 25 "$JOB/cold_${side}.log" | tr '\r' '\n' | grep -v '^\s*$' | tail -n 12 || true
  rm -rf "$root" "$hf"
}
MEASURE_RC=0
HEAD_WALL=none
BASE_WALL=none
if [ "$RC" -eq 0 ]; then
  if run_cold head /tmp/halo; then HEAD_WALL=$COLD_WALL; else MEASURE_RC=$?; fi
  if run_cold base /tmp/halo-base; then BASE_WALL=$COLD_WALL; else MEASURE_RC=$?; fi
else
  echo "SKIP_COLD_MEASURE compare_rc=$RC"
fi
{
  echo "Cold compare.py measure $ROW --point 4096x1 (fresh --root, HF_HOME, HALO_DATA_ROOT, Triton and Inductor caches per side)"
  echo "HF Jobs h200 (1x H200, image public.ecr.aws/whitecircle/halo:hopper-1.3.0), the same job as the 3-repeat compare"
  echo "head_commit: $HEAD  wall_s=$HEAD_WALL"
  echo "base_commit: $BASE  wall_s=$BASE_WALL"
  echo
  echo "HEAD $(grep -m1 '^REFERENCE_RESULT ' "$JOB/cold_head.log" 2>/dev/null || echo 'REFERENCE_RESULT missing')"
  echo "BASE $(grep -m1 '^REFERENCE_RESULT ' "$JOB/cold_base.log" 2>/dev/null || echo 'REFERENCE_RESULT missing')"
} > "$JOB/MEASURE.txt"
cat "$JOB/MEASURE.txt" | cut -c1-400

# --- 4. the record leaves the host, every file's size checked against the bucket ---
stop_watcher
echo "JOB_END $(date -u +%FT%TZ)"
push "$OUT" "$PREFIX/results/$ROW"
push "$JOB" "$PREFIX/logs"
DONE_PUSH=1
echo "JOB_DONE compare_rc=$RC measure_rc=$MEASURE_RC"
[ "$RC" -eq 0 ] && [ "$MEASURE_RC" -eq 0 ]
