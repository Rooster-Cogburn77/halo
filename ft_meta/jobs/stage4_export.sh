#!/usr/bin/env bash
# ft-meta Stage-4 — the merged full-weight export (design §7 fix 5 / V12 a+b; the lead seat's dispatch of Dec 7).
#
#   pull ONE Stage-3 epoch checkpoint -> check it is the one named and comes from the finished run
#   -> merge its LoRA into the base with PEFT -> the V12 parity gate on the model's own Best-of-N rows
#   -> save in SMALL shards (4 GB; every shard <= 5 GiB, or the job refuses)
#   -> reload the export from disk (V12 a: no missing / unexpected keys; the same forward again)
#   -> push, then read the bucket's own tree back against the export manifest.
#
# Why small shards: the public publisher streams this model through a cpu-basic job with about 50 GB of disk, one
# shard at a time, and the base itself ships as a 49.95 GB shard.
# What lands where: gate passed -> runs/merged_export (the publisher's source prefix). Gate failed -> the export
# still goes up, to runs/merged_export_QUARANTINE_parity_failed, and the job exits 1: nothing enters the publish
# prefix unproven, and a decision to accept costs no second job. An export assertion failed -> the export is NOT
# pushed at all (rc 3). The parity report, the export manifest and the bucket readback always go to
# results/stage4_export. Each export prefix is synced as exactly ONE export: remote files that are not in it are
# removed (--delete). Those two prefixes belong to the export alone; nothing else is ever kept there, and
# runs/stage3 is only ever read.
# No trainer card, resume, optimizer or trainer state is ever written into the export.
# THE TEMPLATE: the export ships the pinned reasoning-effort template the gate measured with — the one this model
# was trained and evaluated with, and the same file the kit wrote into the Stage-3 checkpoint — not the base's own
# default; the manifest records both. The export's own tokenizer must then render the measured rows to the token
# ids the gate used, or the job refuses.
#
# Mounted at /outputs/ft_meta/jobs/stage4_export.sh inside the HF Jobs container (image hopper-1.3.0: torch,
# transformers 5.24.1, peft 0.22.0; the kit's own source is not needed — stock classes merge the adapter).
# PREREQS (gated): Stage-3 complete under runs/stage3; the merged BoN dataset + its MANIFEST staged.
set -euo pipefail

TEMPLATE=/outputs/ft_meta/muse-glimmer-reasoning-effort.jinja
TEMPLATE_SHA=d3b1ddb2ded615b720b6d853099747af76e6a141a5f5797856b905bb0e51bc56
BUCKET=RoosterCogburn77/halo-ft-meta
MODEL=meta-models/Muse-Glimmer-30B
REVISION=1297fd7dfeac4598948a5d15886968435c81c2b7
ROWS=/outputs/ft_meta/data/stage3/offline_grpo_mixed_merged.jsonl
MANIFEST=/outputs/ft_meta/data/stage3/offline_grpo_mixed_merged.MANIFEST.json
RUNS=/tmp/runs/stage3
OUT=/tmp/runs/merged_export
RESULTS=/tmp/results/stage4_export
MAX_SHARD_SIZE=4GB
SHARD_LIMIT_BYTES=5368709120     # 5 GiB: the publisher's bound
MAX_PARITY_ROWS=12
PARITY_TOKEN_BUDGET=40000        # adapter logits are held in float32 host memory for the after-merge comparison
TOLERANCE=0.0014                 # V12

# The runner passes the epoch with --checkpoint: checkpoint-77 (epoch 1) or checkpoint-154 (epoch 2).
CHECKPOINT="${STAGE4_CHECKPOINT:-}"
case "$CHECKPOINT" in
  checkpoint-77) EXPECT_STEP=77 ;;
  checkpoint-154) EXPECT_STEP=154 ;;
  *) echo "REFUSING: STAGE4_CHECKPOINT must be checkpoint-77 or checkpoint-154 (got '$CHECKPOINT')" >&2; exit 3 ;;
esac

for f in "$TEMPLATE" "$ROWS" "$MANIFEST"; do
  if [ ! -f "$f" ]; then
    echo "MISSING prereq: $f" >&2
    exit 3
  fi
done
mkdir -p "$RESULTS" "$RUNS"
rm -rf "$OUT"   # the export script refuses a non-empty --out, and a stale export must never be pushed

# The template and the parity rows must be byte-identical to what was pinned and trained on.
python3 - "$TEMPLATE" "$TEMPLATE_SHA" "$ROWS" "$MANIFEST" <<'PYEOF'
import hashlib
import json
import sys

template, template_sha, rows, manifest = sys.argv[1:5]
got = hashlib.sha256(open(template, "rb").read()).hexdigest()
if got != template_sha:
    raise SystemExit(f"TEMPLATE sha256 MISMATCH: staged {got[:16]} != pinned {template_sha[:16]}")
want = json.load(open(manifest, encoding="utf-8"))["output"]["sha256"]
got = hashlib.sha256(open(rows, "rb").read()).hexdigest()
if got != want:
    raise SystemExit(f"PARITY ROWS sha256 MISMATCH: staged {got[:16]} != MANIFEST {want[:16]}")
print(f"template verified: sha256 {template_sha[:16]} | parity rows verified: sha256 {want[:16]} == MANIFEST")
PYEOF

# [OP] fix #1: Python-API preflight, then PULL the one checkpoint (its adapter + sidecars).
python3 /outputs/ft_meta/pipeline/bucket_io.py preflight --bucket "$BUCKET"
python3 /outputs/ft_meta/pipeline/bucket_io.py pull-dir --prefix "runs/stage3/$CHECKPOINT" --local "$RUNS/$CHECKPOINT" --bucket "$BUCKET"

# The checkpoint must be complete, be the one named, come from the finished run, and sit on THIS base revision.
python3 /outputs/ft_meta/pipeline/sft_adapter_root.py --run-dir "$RUNS" --list > "$RESULTS/adapters.json" \
  || { echo "no complete checkpoint under runs/stage3/$CHECKPOINT" >&2; exit 3; }
if ! python3 - "$RESULTS/adapters.json" "$CHECKPOINT" "$EXPECT_STEP" "$RUNS/$CHECKPOINT/adapter_config.json" "$MODEL" "$REVISION" <<'PYEOF'
import json
import sys

found = json.loads(open(sys.argv[1], encoding="utf-8").read().split("FINAL_ADAPTERS:", 1)[1])
name, step, cfg_path, model, revision = sys.argv[2:7]
if len(found) != 1 or found[0]["checkpoint"] != name or found[0]["global_step"] != int(step):
    raise SystemExit(f"the pulled checkpoint is not what was asked for: {[ (c['checkpoint'], c['global_step'], c['max_steps']) for c in found ]} (wanted {name} at step {step})")
cfg = json.load(open(cfg_path, encoding="utf-8"))
if cfg.get("base_model_name_or_path") != model or cfg.get("revision") != revision:
    raise SystemExit(f"the adapter was not trained on the pinned base: {cfg.get('base_model_name_or_path')}@{cfg.get('revision')}")
if cfg.get("peft_type") != "LORA":
    raise SystemExit(f"not a LoRA adapter: {cfg.get('peft_type')}")
print(f"checkpoint verified: {name} at step {found[0]['global_step']} of {found[0]['max_steps']}, r={cfg.get('r')} alpha={cfg.get('lora_alpha')} on {model}@{revision[:8]}")
PYEOF
then
  echo "checkpoint pre-flight failed — nothing merged" >&2
  exit 3
fi

# --- the export, in the background under `wait`: a trapped signal interrupts `wait` at once (a foreground child
# would defer the trap for its whole run). The export writes only under /tmp.
DONE_PUSH=0
EXPORT_PID=""
TAIL_PID=""
final_push() {  # once: the normal exit and the signal traps share it
  [ "$DONE_PUSH" -eq 1 ] && return 0
  DONE_PUSH=1
  python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix results/stage4_export --bucket "$BUCKET" \
    || { echo "RESULTS PUSH FAILED — /tmp results die with the container" >&2; return 1; }
}
on_signal() {
  local sig="$1" code="$2"
  echo "SIG$sig: stopping the export; nothing merged is pushed" >&2
  [ -n "$TAIL_PID" ] && kill "$TAIL_PID" 2>/dev/null || true
  [ -n "$EXPORT_PID" ] && kill -TERM "$EXPORT_PID" 2>/dev/null || true
  final_push || true
  exit "$code"
}
trap 'on_signal TERM 143' TERM
trap 'on_signal INT 130' INT
trap 'on_signal HUP 129' HUP
trap '[ -n "$TAIL_PID" ] && kill "$TAIL_PID" 2>/dev/null || true; final_push || true' EXIT

rc=0
python3 /outputs/ft_meta/pipeline/merge_parity_export.py \
  --base "$MODEL" --base-revision "$REVISION" \
  --adapter "$RUNS/$CHECKPOINT" --out "$OUT" \
  --parity-rows "$ROWS" --template "$TEMPLATE" \
  --max-parity-rows "$MAX_PARITY_ROWS" --parity-token-budget "$PARITY_TOKEN_BUDGET" --tolerance "$TOLERANCE" \
  --max-shard-size "$MAX_SHARD_SIZE" --shard-limit-bytes "$SHARD_LIMIT_BYTES" --report-dir "$RESULTS" \
  >"$RESULTS/stage4_export.log" 2>&1 &
EXPORT_PID=$!
tail -f "$RESULTS/stage4_export.log" &
TAIL_PID=$!
wait "$EXPORT_PID" || rc=$?
kill "$TAIL_PID" 2>/dev/null || true
wait "$TAIL_PID" 2>/dev/null || true
TAIL_PID=""
echo "export rc=$rc (0 = gate passed; 1 = parity failed, quarantined; 2 = refused, nothing written; 3 = an export assertion failed)"

echo "--- gate + export assertions + reload (the export's own lines) ---"
grep -E "^V12_PARITY |^EXPORT_ASSERTIONS |^RELOAD_CHECK |^parity rows:|^  merged forward" "$RESULTS/stage4_export.log" || true

# --- push: passed -> the publish prefix; parity failed -> quarantine; anything else -> results only --------------
PREFIX=""
if [ "$rc" -eq 0 ]; then
  PREFIX=runs/merged_export
elif [ "$rc" -eq 1 ]; then
  PREFIX=runs/merged_export_QUARANTINE_parity_failed
fi
push_rc=0
if [ -n "$PREFIX" ] && [ -d "$OUT" ]; then
  push_ok=0
  for attempt in 1 2 3; do  # a sync is idempotent: a retry uploads only what is not there yet
    if python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$OUT" --prefix "$PREFIX" --bucket "$BUCKET" --delete; then
      push_ok=1
      break
    fi
    echo "EXPORT PUSH attempt $attempt failed" >&2
    sleep 20
  done
  if [ "$push_ok" -ne 1 ]; then
    echo "EXPORT PUSH FAILED — /tmp dies with the container" >&2
    push_rc=1
  fi
fi

# --- readback: the bucket's own tree against the export manifest — the size of every file, and the bucket's
# content hash (xet_hash) of each, recorded beside the manifest's sha256s.
readback_rc=0
if [ "$push_rc" -eq 0 ] && [ -n "$PREFIX" ]; then
  python3 - "$BUCKET" "$PREFIX" "$RESULTS/export_manifest.json" "$RESULTS/bucket_readback.json" <<'PYEOF' || readback_rc=$?
import json
import os
import sys

from huggingface_hub import HfApi

bucket, prefix, manifest_path, out_path = sys.argv[1:5]
token = os.environ.get("HF_TOKEN")
if not token:
    raise SystemExit("ERROR: HF_TOKEN missing in environment")
want = json.load(open(manifest_path, encoding="utf-8"))["files"]
have = {}
for item in HfApi(token=token).list_bucket_tree(bucket, prefix=prefix, recursive=True):
    if getattr(item, "type", "") != "file":
        continue
    path = str(getattr(item, "path", "")).lstrip("/")
    rel = path[len(prefix) + 1 :] if path.startswith(prefix + "/") else path
    have[rel] = {"bytes": int(getattr(item, "size", -1)), "xet_hash": getattr(item, "xet_hash", None)}
missing = sorted(set(want) - set(have))
extra = sorted(set(have) - set(want))
wrong_size = sorted(r for r in want if r in have and have[r]["bytes"] != want[r]["bytes"])
report = {
    "bucket": bucket,
    "prefix": prefix,
    "files": have,
    "missing": missing,
    "extra": extra,
    "size_mismatch": wrong_size,
    "manifest_bytes": sum(v["bytes"] for v in want.values()),
    "bucket_bytes": sum(v["bytes"] for v in have.values()),
    "xet_hash_on_every_file": bool(have) and all(v["xet_hash"] for v in have.values()),
}
report["ok"] = not missing and not extra and not wrong_size
with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
    fh.write(json.dumps(report, sort_keys=True, indent=1) + "\n")
print("BUCKET_READBACK " + json.dumps(report | {"files": len(have)}, sort_keys=True), flush=True)
sys.exit(0 if report["ok"] else 1)
PYEOF
fi
final_push || push_rc=1

echo "--- readback ---"
echo "checkpoint: $CHECKPOINT | export rc: $rc | pushed prefix: ${PREFIX:-none} | push rc: $push_rc | readback rc: $readback_rc"
du -sh "$OUT" 2>/dev/null || true
find "$OUT" -maxdepth 1 -type f -name 'model-*.safetensors' -printf '%12s  %f\n' 2>/dev/null | sort -k2 || true
ls -la "$RESULTS" 2>/dev/null || true
echo "STAGE4_EXPORT_RC=$rc PREFIX=${PREFIX:-none} PUSH_RC=$push_rc READBACK_RC=$readback_rc"
if [ "$rc" -ne 0 ] || [ "$push_rc" -ne 0 ] || [ "$readback_rc" -ne 0 ]; then
  exit 1
fi
exit 0
