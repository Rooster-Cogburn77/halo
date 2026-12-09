#!/usr/bin/env bash
# ft-meta Stage-3 — offline GRPO directly on the BASE model ([OP] pivot, Dec 6; GO on Option 2, Dec 7;
# design §23/§24):
# kit overlay -> bucket preflight -> the MERGED dataset checked against its MANIFEST (sha256, shape, and
# a config that agrees with the manifest's plan) BEFORE any GPU time -> offline.py on the lane yaml AS IS
# (no adapter to pull, no merge: the policy is the base + a fresh LoRA; the KL reference is the base with
# its adapters disabled) -> 2 EPOCHS with a checkpoint at each epoch boundary and ~10-15 groups held out
# -> checkpoints pushed while it trains -> verified pushes + the per-epoch held-out separation readback
# + the peak-alloc readback.
#
# Mounted at /outputs/ft_meta/jobs/stage3.sh inside the HF Jobs container (image hopper-1.3.0).
# KIT SOURCE: the clone's UNMODIFIED source @ 2e91de0e via jobs/kit_overlay.lib.sh — NOT the
# image's own /workspace, which is v1.3.0 @ 14a6ce319 and predates Muse Glimmer support.
# PREREQS (gated): the merged dataset + its MANIFEST at /outputs/ft_meta/data/stage3/
# offline_grpo_mixed_merged.* (pipeline/merge_bon_sets.py writes them; [OP] signs the manifest off).
set -euo pipefail

CONFIG=/outputs/ft_meta/configs/offline_grpo_lora_1gpu.yaml
DATA=/outputs/ft_meta/data/stage3/offline_grpo_mixed_merged.jsonl
MANIFEST=/outputs/ft_meta/data/stage3/offline_grpo_mixed_merged.MANIFEST.json
RESULTS=/tmp/results/stage3
RUNS=/tmp/runs/stage3
BUCKET=RoosterCogburn77/halo-ft-meta
TEMPLATE_PINNED=/outputs/ft_meta/muse-glimmer-reasoning-effort.jinja
TEMPLATE_SHA=d3b1ddb2ded615b720b6d853099747af76e6a141a5f5797856b905bb0e51bc56
KIT_SRC=/outputs/ft_meta/kit
KIT=/tmp/kit
KIT_COMMIT=2e91de0e3aab1387d608845ecc3ec119c7924775
PUSH_EVERY=600

mkdir -p "$RESULTS" "$RUNS"
if [ ! -f "$CONFIG" ] || [ ! -f "$DATA" ] || [ ! -f "$MANIFEST" ]; then
  echo "MISSING prereq (config / merged BoN dataset + MANIFEST at $DATA — run the bon stages, then pipeline/merge_bon_sets.py)" >&2
  exit 3
fi
# shellcheck source=kit_overlay.lib.sh
source /outputs/ft_meta/jobs/kit_overlay.lib.sh
kit_overlay "$TEMPLATE_PINNED" "$TEMPLATE_SHA"
python3 /outputs/ft_meta/pipeline/bucket_io.py preflight --bucket "$BUCKET"

# Before any GPU time, on CPU: the dataset must be byte-identical to the merged manifest ([OP]'s
# sign-off artifact), its rows must pass the kit's contract, and the yaml must carry the plan the
# manifest was written with — a stale or hand-edited number stops here, not after the model load.
python3 - "$DATA" "$MANIFEST" "$CONFIG" <<'PYEOF'
import hashlib
import json
import re
import sys

data, manifest_path, config_path = sys.argv[1], sys.argv[2], sys.argv[3]
manifest = json.load(open(manifest_path, encoding="utf-8"))
got = hashlib.sha256(open(data, "rb").read()).hexdigest()
if got != manifest["output"]["sha256"]:
    raise SystemExit(f"DATASET sha256 MISMATCH: staged {got[:16]} != MANIFEST {manifest['output']['sha256'][:16]}")
rows = [json.loads(line) for line in open(data, encoding="utf-8") if line.strip()]
bad = [i for i, r in enumerate(rows) if not (isinstance(r.get("prompt"), list) and r.get("completions") and len(r["completions"]) == len(r.get("rewards", [])))]
groups = len(rows)
completions = sum(len(r["completions"]) for r in rows)
mixed = sum(1 for r in rows if 0 < sum(1 for x in r["rewards"] if x > 0) < len(r["rewards"]))
binary = all(set(r["rewards"]) <= {0.0, 1.0} for r in rows)
if bad or groups == 0 or mixed != groups or not binary:
    raise SystemExit(f"BoN dataset failed its pre-flight shape check: malformed={len(bad)} groups={groups} mixed={mixed} binary={binary}")
if groups != manifest["output"]["rows"]:
    raise SystemExit(f"row count {groups} disagrees with the MANIFEST {manifest['output']['rows']}")
plan = manifest["split_plan"]
text = open(config_path, encoding="utf-8").read()

def cfg(key):
    m = re.search(rf"(?m)^{key}:[ \t]*([^\s#]+)", text)  # the value ends at any whitespace: [^ \t#] would run across lines
    return m.group(1) if m else None

for key, want in (("num_train_epochs", plan["epochs"]), ("test_size", plan["test_size"]), ("save_steps", plan["save_steps"]), ("eval_steps", plan["eval_steps"]), ("gradient_accumulation_steps", 16)):
    have = cfg(key)
    if have is None or float(have) != float(want):
        raise SystemExit(f"config {key} is {have!r} but the merged manifest's plan says {want!r}: resolve the yaml from the manifest first")
print(json.dumps({"sha256": got[:16], "groups": groups, "completions": completions, "malformed_rows": len(bad), "mixed_groups": mixed, "rewards_strict_binary": binary, "plan": {k: plan[k] for k in ("test_size", "eval_groups", "train_groups", "steps_per_epoch", "total_steps", "save_steps", "checkpoints_expected")}}, sort_keys=True))
print(f"dataset verified: sha256 {got[:16]} == MANIFEST | {plan['eval_groups']} groups held out, {plan['train_groups']} train | {plan['steps_per_epoch']} steps per epoch x {plan['epochs']}")
PYEOF

cd "$KIT"
# Checkpoints leave the container while it trains: a job that dies keeps what it saved.
# --- the training run, the pushes, and what a kill leaves behind --------------------------------------
# [OP] audit (Dec 7): a foreground `torchrun | tee` defeats the traps. While bash waits on a FOREGROUND child it
# defers a trapped signal until that child exits, so a timeout kill's SIGTERM never reached a push — and the
# periodic loop pushed only $RUNS, never the training log. Now: training runs in the BACKGROUND under `wait` (a
# trapped signal interrupts `wait` at once); TERM / INT / HUP stop training and run the final push; the periodic
# loop pushes BOTH directories. How long the platform's kill leaves for that last push is UNKNOWN from here:
# the periodic push is the guarantee, the trap is the best effort. (The resolver downstream only trusts a
# checkpoint whose trainer_state.json — committed last — is present, so a half-written final save is never used.)
DONE_PUSH=0
TRAIN_PID=""
PUSHER_PID=""
TAIL_PID=""
push_runs() {
  python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RUNS" --prefix runs/stage3 --bucket "$BUCKET"
}
push_results() {
  python3 /outputs/ft_meta/pipeline/bucket_io.py push-dir --local "$RESULTS" --prefix results/stage3 --bucket "$BUCKET"
}
final_push() {  # once: the normal exit and the signal traps share it
  [ "$DONE_PUSH" -eq 1 ] && return 0
  DONE_PUSH=1
  local prc=0
  push_results || { echo "RESULTS PUSH FAILED — /tmp results die with the container" >&2; prc=1; }
  push_runs || { echo "RUNS PUSH FAILED — /tmp checkpoints die with the container" >&2; prc=1; }
  return "$prc"
}
on_signal() {
  local sig="$1" code="$2" prc=0
  echo "SIG$sig: stopping training and pushing what exists" >&2
  [ -n "$TRAIN_PID" ] && kill -TERM "$TRAIN_PID" 2>/dev/null || true  # torchrun stops its worker on TERM
  [ -n "$PUSHER_PID" ] && kill "$PUSHER_PID" 2>/dev/null || true
  [ -n "$TAIL_PID" ] && kill "$TAIL_PID" 2>/dev/null || true
  final_push && prc=0 || prc=1
  echo "stage3 interrupted by SIG$sig (training stopped, final push rc=$prc)" >&2
  exit "$code"
}
trap 'on_signal TERM 143' TERM
trap 'on_signal INT 130' INT
trap 'on_signal HUP 129' HUP
trap '[ -n "$PUSHER_PID" ] && kill "$PUSHER_PID" 2>/dev/null || true; [ -n "$TAIL_PID" ] && kill "$TAIL_PID" 2>/dev/null || true; final_push || true' EXIT

(
  while true; do
    sleep "$PUSH_EVERY"
    push_results >/dev/null 2>&1 || echo "results push did not run yet (no log yet, or a transient failure)" >&2
    push_runs >/dev/null 2>&1 || echo "checkpoint push did not run yet (nothing saved, or a transient failure)" >&2
  done
) &
PUSHER_PID=$!

# The FILE is what gets pushed (unbuffered, so a periodic push carries current lines); `tail -f` keeps the job
# console seeing training. No pipeline: $! is torchrun itself and `wait` returns ITS exit status.
rc=0
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 torchrun --nproc_per_node=1 scripts/training/grpo/offline.py "$CONFIG" >"$RESULTS/stage3_train.log" 2>&1 &
TRAIN_PID=$!
tail -f "$RESULTS/stage3_train.log" &
TAIL_PID=$!
wait "$TRAIN_PID" || rc=$?
echo "training rc=$rc"
kill "$TAIL_PID" 2>/dev/null || true
wait "$TAIL_PID" 2>/dev/null || true
TAIL_PID=""
kill "$PUSHER_PID" 2>/dev/null || true
wait "$PUSHER_PID" 2>/dev/null || true
PUSHER_PID=""

# The per-epoch readout [OP] asked for: on the HELD-OUT groups, the mean per-token log-prob of the
# passing completions (eval_positive/logps_mean) against the failing ones (eval_negative/logps_mean,
# eval_negative/logps_unclamped_mean) at every eval step = every epoch boundary. A rising positive
# log-prob without a widening gap is drift, not learning. (halo/trainers/grpo/offline/trainer.py
# _SIGN_METRIC_KEYS + halo/trainers/metrics/world_metrics.py; each checkpoint's trainer_state.json
# carries the whole log_history, so the last one is read.)
# The REFERENCE rows are the frozen base (the policy with its adapters off), scored on the same held-out
# completions at the same steps. Which key is exact: the trainer floors the reference at min_log_prob on
# negative-advantage rows before the objective caps it 5 nats (KL_LOGRATIO_CLAMP) above the policy
# (offline_loss.py:20-27, logratio.py:84-88), so `ref_logps_unclamped` — recorded for the NEGATIVE sign only —
# is the base's true figure there, and positive/ref_logps_mean is exact unless a token fell by more than 5 nats.
# The reference gap is therefore taken as positive/ref_logps_mean - negative/ref_logps_unclamped_mean.
echo "--- per-epoch held-out separation readback ---"
python3 - "$RUNS" <<'PYEOF'
import glob
import json
import math
import os
import sys

run = sys.argv[1]

def step_of(path):
    return int(os.path.basename(os.path.dirname(path)).split("-")[-1])

states = sorted(glob.glob(os.path.join(run, "checkpoint-*", "trainer_state.json")), key=step_of)
if not states:
    print("no checkpoint state to read under " + run)
    raise SystemExit(0)
state = json.load(open(states[-1], encoding="utf-8"))
print(json.dumps({"checkpoints": [step_of(p) for p in states], "global_step": state.get("global_step"), "max_steps": state.get("max_steps")}, sort_keys=True))
EVAL_KEYS = (
    "eval_positive/logps_mean", "eval_negative/logps_mean", "eval_negative/logps_unclamped_mean",
    "eval_positive/ref_logps_mean", "eval_negative/ref_logps_mean", "eval_negative/ref_logps_unclamped_mean",
    "eval_positive/kl_mean", "eval_negative/kl_mean", "eval_loss",
)
history = state.get("log_history", [])
for entry in history:
    if not any(k.startswith("eval_") for k in entry):
        continue
    row = {k: entry[k] for k in ("step", "epoch") + EVAL_KEYS if k in entry}
    pos, neg = entry.get("eval_positive/logps_mean"), entry.get("eval_negative/logps_mean")
    rpos, rneg = entry.get("eval_positive/ref_logps_mean"), entry.get("eval_negative/ref_logps_unclamped_mean")
    if pos is not None and neg is not None:
        row["separation_pos_minus_neg"] = round(pos - neg, 5)
    if rpos is not None and rneg is not None:
        row["reference_separation_pos_minus_neg"] = round(rpos - rneg, 5)
        if pos is not None and neg is not None:
            row["separation_gain_over_reference"] = round((pos - neg) - (rpos - rneg), 5)
    print("EVAL " + json.dumps(row, sort_keys=True))
by_epoch = {}
for entry in history:
    if "loss" in entry and not any(k.startswith("eval_") for k in entry):
        by_epoch.setdefault(math.ceil(entry.get("epoch", 0)), []).append(entry)  # (0,1] -> epoch 1: a boundary step stays in its own epoch
for epoch in sorted(by_epoch):
    first, last = by_epoch[epoch][0], by_epoch[epoch][-1]
    print("TRAIN " + json.dumps({"epoch": epoch, "first_step": first.get("step"), "last_step": last.get("step"), "train_positive_logps_first": first.get("positive/logps_mean"), "train_positive_logps_last": last.get("positive/logps_mean"), "train_negative_logps_last": last.get("negative/logps_mean"), "loss_first": first.get("loss"), "loss_last": last.get("loss")}, sort_keys=True))
PYEOF

echo "--- peak-alloc readback (mandatory, V1 runtime gate) ---"
grep -iE "peak|allocated|OOM" "$RESULTS/stage3_train.log" | tail -20 || true

# ALWAYS push — completed checkpoints survive a partial failure ([OP] fix #1). The EXIT trap's own call is a no-op.
push_rc=0
final_push || push_rc=1
echo "--- runs/stage3 readback ---"
find "$RUNS" -mindepth 1 -maxdepth 2 -printf '%y %12s  %P\n' | sort -k3
echo "stage3 complete: training rc=$rc, push rc=$push_rc (runs/stage3 = one checkpoint per epoch boundary + results/stage3)"
if [ "$rc" -ne 0 ] || [ "$push_rc" -ne 0 ]; then
  exit 1
fi
exit 0
