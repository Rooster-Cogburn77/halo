#!/usr/bin/env bash
set -euo pipefail
: "${CPU16_BUCKET:?bucket}"
: "${HF_TOKEN:?token}"
: "${CPU16_ROWS:?comma-separated rows}"
: "${CPU16_HEAD:?head commit}"
: "${CPU16_PREFIX:?bucket prefix}"
BASE="2e91de0e3aab1387d608845ecc3ec119c7924775"
ROOT=/tmp/refroot; JOB=/tmp/job; mkdir -p "$ROOT/results" "$JOB"
export HF_HOME=/tmp/hf PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HALO_DATA_ROOT=/tmp/halo_data TRITON_CACHE_DIR=/tmp/triton TORCHINDUCTOR_CACHE_DIR=/tmp/inductor
echo "JOB_START $(date -u +%FT%TZ) host=$(hostname) nproc=$(nproc) gcc=$(which gcc || echo NONE)"
cat > "$JOB/bucket_io.py" <<'PY'
import json, os, sys
from pathlib import Path
from huggingface_hub import HfApi
B = os.environ["CPU16_BUCKET"]
def lmap(r): return {p.relative_to(r).as_posix(): p.stat().st_size for p in r.rglob("*") if p.is_file()}
def rmap(api, pref):
    h, out = pref.strip("/") + "/", {}
    for it in api.list_bucket_tree(B, prefix=pref.strip("/"), recursive=True):
        if getattr(it, "type", "") == "file":
            f = str(getattr(it, "path", "")).lstrip("/")
            if f.startswith(h): out[f[len(h):]] = int(getattr(it, "size", -1))
    return out
cmd, loc, pref = sys.argv[1], Path(sys.argv[2]), sys.argv[3].strip("/")
api = HfApi(token=os.environ["HF_TOKEN"])
if cmd == "push":
    api.sync_bucket(str(loc), f"hf://buckets/{B}/{pref}", quiet=True)
    h, t = lmap(loc), rmap(api, pref)
    bad = sorted(k for k, sz in h.items() if t.get(k) != sz)
    print(("BUCKET_PUSH_OK " if not bad else "BUCKET_PUSH_MISMATCH ") + json.dumps({"prefix": pref, "files": len(h), "bad": bad[:10]}), flush=True)
    raise SystemExit(0 if not bad else 4)
loc.mkdir(parents=True, exist_ok=True)
api.sync_bucket(f"hf://buckets/{B}/{pref}", str(loc), quiet=True)
print("BUCKET_PULL_OK " + json.dumps({"prefix": pref, "files": len(lmap(loc))}), flush=True)
PY
DONE_PUSH=0
flush() {
  if [ "$DONE_PUSH" = "0" ]; then
    python3 "$JOB/bucket_io.py" push "$ROOT/results" "$CPU16_PREFIX/results" || true
    python3 "$JOB/bucket_io.py" push "$JOB" "$CPU16_PREFIX/job" || true
  fi
}
trap flush EXIT
python3 "$JOB/bucket_io.py" pull "$JOB/inputs" "$CPU16_PREFIX/inputs"
rm -rf /tmp/halo /tmp/halo-base
git clone -q "$JOB/inputs/repo.bundle" /tmp/halo
git -C /tmp/halo checkout -q --detach "$CPU16_HEAD"
[ "$(git -C /tmp/halo rev-parse HEAD)" = "$CPU16_HEAD" ]
[ -z "$(git -C /tmp/halo status --porcelain)" ]
git -C /tmp/halo diff --quiet "$BASE" "$CPU16_HEAD" -- scripts/benchmarks/reference/
git clone -q --no-hardlinks /tmp/halo /tmp/halo-base
git -C /tmp/halo-base checkout -q --detach "$BASE"
rm -rf "$JOB/inputs"
export PYTHONPATH=/tmp/halo
cd /tmp/halo
python3 -c "import halo.data.pipeline.native_text_ops as m; assert m.__file__.startswith('/tmp/halo/'), m.__file__; print('SOURCE_OK', m.__file__)"
[ -z "$(git -C /tmp/halo status --porcelain)" ]
IFS=',' read -ra ROWS <<< "$CPU16_ROWS"
for ROW in "${ROWS[@]}"; do
  echo "COMPARE_START $ROW $(date -u +%FT%TZ)"
  python3 scripts/benchmarks/reference/compare.py run "$ROW" --base "$BASE" --root "$ROOT" --repeats 3
  python3 scripts/benchmarks/reference/compare.py report "$ROOT/results/$ROW" | tee "$JOB/REPORT_${ROW}.txt"
  python3 "$JOB/bucket_io.py" push "$ROOT/results/$ROW" "$CPU16_PREFIX/results/$ROW" || true
  python3 "$JOB/bucket_io.py" push "$JOB" "$CPU16_PREFIX/job" || true
done
: > "$JOB/MEASURE.txt"
for SIDE in head base; do
  TREE=/tmp/halo; [ "$SIDE" = "base" ] && TREE=/tmp/halo-base
  for ROW in "${ROWS[@]}"; do
    rm -rf "/tmp/hf_m_${SIDE}_${ROW}" "/tmp/mroot_${SIDE}_${ROW}"
    mkdir -p "/tmp/hf_m_${SIDE}_${ROW}"
    s=$(date +%s)
    (cd "$TREE" && PYTHONPATH="$TREE" HF_HOME="/tmp/hf_m_${SIDE}_${ROW}" python3 scripts/benchmarks/reference/compare.py measure "$ROW" --root "/tmp/mroot_${SIDE}_${ROW}") > "$JOB/measure_${SIDE}_${ROW}.log" 2>&1
    e=$(date +%s)
    line=$(grep 'REFERENCE_RESULT ' "$JOB/measure_${SIDE}_${ROW}.log" | tail -n 1 || true)
    echo "MEASURE side=$SIDE row=$ROW wall_s=$((e - s)) $line" | tee -a "$JOB/MEASURE.txt"
  done
done
python3 "$JOB/bucket_io.py" push "$ROOT/results" "$CPU16_PREFIX/results"
python3 "$JOB/bucket_io.py" push "$JOB" "$CPU16_PREFIX/job"
DONE_PUSH=1
echo "JOB_DONE $(date -u +%FT%TZ)"
