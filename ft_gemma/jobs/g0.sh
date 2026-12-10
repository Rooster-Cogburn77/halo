#!/usr/bin/env bash
# ft_gemma/jobs/g0.sh: the G0 feasibility check of ft-gemma (Track 14), run ON THE INSTANCE by brev_remote_stage.sh
# with the stage g0, after its minute-1 checks (driver >= R580, /tmp >= 150 GB free, the docker GPU canary).
#
# Three trainer runs inside public.ecr.aws/whitecircle/halo:hopper-1.3.0, in order, each for G0_STEPS optimizer steps
# at the pinned base model and each under its own time budget, all under one wall clock of G0_WALL_S seconds:
#   sft_512    scripts/training/sft.py           ft_gemma/configs/g0_sft_lora.yaml   --max_length=512
#   sft_2048   scripts/training/sft.py           ft_gemma/configs/g0_sft_lora.yaml   --max_length=2048
#   grpo_2048  scripts/training/grpo/offline.py  ft_gemma/configs/g0_grpo_lora.yaml  --max_prompt_length=512
#                                                                                 --max_completion_length=1536
# One process each: torchrun is not needed for one GPU (human-docs/cli.md, "The CLI picks the launcher").
#
# Writes, all under $ROOT/g0 and nothing outside $ROOT on the instance: per run console.log, log/run.log (Halo's own
# tee of its console), mem_used_mib.csv and result.json; then G0.json, and at $ROOT the LANE_MANIFEST.txt that holds
# the sha256 of every file under g0/. The containers' own writable layer is the one thing outside $ROOT: it lives in
# docker's storage and --rm deletes it with the container. Every path a toolkit or library writes by default is
# pointed under $ROOT first (HF_HOME, HALO_DATA_ROOT, HOME, TMPDIR, the Triton and inductor caches).
#
# Memory, two measures per run, both recorded:
#  - sampled: `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` every G0_SAMPLE_S seconds while the
#    run lives. The whole device, context and non-torch allocations included. A 2 s sampler can miss a shorter spike,
#    so it is a lower bound of the device peak.
#  - the trainer's own: Halo logs peak allocated memory in only one place, EfficiencyCallback, which the two configs
#    enable (enable_efficiency_metrics: true). At every logged step after its two warm-up steps it merges its figures
#    into the line the HF Trainer prints (halo/callbacks/efficiency.py: on_log does
#    logs.update(asdict(self.memory)), _record_memory fills it from torch.cuda.max_memory_allocated / 2**30, and
#    on_step_begin resets the peak counter at each step start). The keys, as agent-docs/training-methods/callbacks.md
#    lists them, take no prefix. The HF Trainer prints its logs as a dict literal whose floats are quoted strings
#    (the form seen in the CPU rehearsal), so the step's line carries: 'allocated_gb': '48.1', 'reserved_gb': '50.2',
#    'peak_allocated_gb': '61.2', 'training_peak_allocated_gb': '61.2'. The first peak is that step's, the second the
#    run's over its logged steps. Both are the allocator's, in GiB, and leave out what nvidia-smi sees beside it.
#    With G0_STEPS 3 only step 3 is logged with memory: steps 1 and 2 are warm-up. Without the callback Halo prints
#    no memory line; its other memory messages are a WARNING from 92 % of the device after the first optimizer step
#    (halo/trainers/distributed_trainer.py, thin_memory_margin_message: "RANK 0: peak allocated X GiB is Y% of the
#    device's Z GiB after the first optimizer step") and, on a failed step, the ERROR
#    "RANK 0: torch.OutOfMemoryError in training_step".
#
# It ends with ONE final line, G0_VERDICT PASS|FAIL|PARTIAL <reason>, and exits 0 whenever it ran to its own end:
#   PASS    every run exited 0, printed "training completed successfully!", and peaked under G0_PEAK_MIB_LIMIT by both
#           measures.
#   FAIL    a run failed: an exit code that is not the clock's, a zero exit without the completion line, a peak at or
#           over the limit, or a completed run whose log carries no measured trainer memory line. The reason names
#           the run and quotes the first out-of-memory line of its log when there is one.
#   PARTIAL a clock stopped it (the wall clock, a run's own budget, the download budget) before every run completed,
#           and nothing failed. What did complete is in G0.json and in the reason.
# It exits 0 whenever it ran to its own end, whatever the verdict, and 3 when it refused before running (a missing
# input, for instance: no verdict is then claimed). The one other exit is 143: the stage script's TERM stopped a
# run, nothing more started, and the verdict line above it still says what completed.
#
# Settings come from the environment, each with its default:
#   ROOT=/tmp/ft_gemma  REPO=/tmp/halo  TRAIN_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
#   MODEL=google/gemma-4-26B-A4B-it  MODEL_REVISION=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
#   G0_SFT_ROWS=ft_gemma/data/sft_train.jsonl (the lane's SFT rows, by path in the checkout)
#   G0_WALL_S=1500  G0_BUDGET_DATA_S=60  G0_BUDGET_DOWNLOAD_S=480  G0_BUDGET_SFT512_S=300
#   G0_BUDGET_SFT2048_S=300  G0_BUDGET_GRPO2048_S=300  G0_MIN_START_S=60 (a run starts only with this much left)
#   G0_STEPS=3  G0_PEAK_MIB_LIMIT=73728 (72 GiB)  G0_SFT_SLICE_ROWS=384  G0_GROUP_ROWS=4  G0_FILL_CHARS=12000
#   G0_SAMPLE_S=2  G0_OVERWRITE=0 (1 lets a fresh run replace a stale $ROOT/g0)
set -euo pipefail

ROOT="${ROOT:-/tmp/ft_gemma}"
REPO="${REPO:-/tmp/halo}"
TRAIN_IMAGE="${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
MODEL="${MODEL:-google/gemma-4-26B-A4B-it}"
MODEL_REVISION="${MODEL_REVISION:-4d7ae4984b7db7de8f8457170b3f1a419ee76d52}"
G0_SFT_ROWS="${G0_SFT_ROWS:-ft_gemma/data/sft_train.jsonl}"
G0_WALL_S="${G0_WALL_S:-1500}"
G0_BUDGET_DATA_S="${G0_BUDGET_DATA_S:-60}"
G0_BUDGET_DOWNLOAD_S="${G0_BUDGET_DOWNLOAD_S:-480}"
G0_BUDGET_SFT512_S="${G0_BUDGET_SFT512_S:-300}"
G0_BUDGET_SFT2048_S="${G0_BUDGET_SFT2048_S:-300}"
G0_BUDGET_GRPO2048_S="${G0_BUDGET_GRPO2048_S:-300}"
G0_MIN_START_S="${G0_MIN_START_S:-60}"
G0_STEPS="${G0_STEPS:-3}"
G0_PEAK_MIB_LIMIT="${G0_PEAK_MIB_LIMIT:-73728}"
G0_SFT_SLICE_ROWS="${G0_SFT_SLICE_ROWS:-384}"
G0_GROUP_ROWS="${G0_GROUP_ROWS:-4}"
G0_FILL_CHARS="${G0_FILL_CHARS:-12000}"
G0_SAMPLE_S="${G0_SAMPLE_S:-2}"
G0_OVERWRITE="${G0_OVERWRITE:-0}"
SFT_CONFIG="ft_gemma/configs/g0_sft_lora.yaml"
GRPO_CONFIG="ft_gemma/configs/g0_grpo_lora.yaml"
SFT_SCRIPT="scripts/training/sft.py"
GRPO_SCRIPT="scripts/training/grpo/offline.py"
RUNS=(sft_512 sft_2048 grpo_2048)
G0_DIR="$ROOT/g0"
STARTED=0
DEADLINE=0
RC=0
SECONDS_SPENT=0
TRAINER_PID=""
SIGNALLED=0
STOPPED_BY_SIGNAL=0
CONTAINERS=()

die() { echo "FATAL: $*" >&2; exit 3; }
now() { date +%s; }
left() { echo $(( DEADLINE - $(now) )); }
# json_safe STRING: STRING with its backslashes and double quotes escaped, for the facts file. A missing argument is
# the empty string: under `set -u` an empty pipeline result must not end the job, the verdict still speaks.
json_safe() { local s="${1-}"; s="${s//\\/\\\\}"; printf '%s' "${s//\"/\\\"}"; }
for name in G0_WALL_S G0_BUDGET_DATA_S G0_BUDGET_DOWNLOAD_S G0_BUDGET_SFT512_S G0_BUDGET_SFT2048_S G0_BUDGET_GRPO2048_S \
  G0_MIN_START_S G0_STEPS G0_PEAK_MIB_LIMIT G0_SFT_SLICE_ROWS G0_GROUP_ROWS G0_FILL_CHARS G0_SAMPLE_S; do
  [[ "${!name}" =~ ^[1-9][0-9]*$ ]] || die "$name must be a positive integer, got '${!name}'"
done

# Whatever ends this script, its containers go with it: a killed docker client leaves one behind.
cleanup() { local container; for container in ${CONTAINERS[@]+"${CONTAINERS[@]}"}; do docker rm -f "$container" >/dev/null 2>&1 || true; done; }
trap cleanup EXIT
# A TERM from the stage script reaches the trainer: wait returns at once and the run is summarized, not abandoned.
on_signal() {
  SIGNALLED=1
  if [ -n "$TRAINER_PID" ]; then kill -TERM "$TRAINER_PID" 2>/dev/null || true; else exit 143; fi
}
trap on_signal TERM INT HUP

# ---- preflight: everything the job reads, before anything runs -------------------------------------------------------
for tool in nvidia-smi docker timeout sha256sum; do
  command -v "$tool" >/dev/null 2>&1 || die "$tool is absent on this host"
done
[ -f "$REPO/$G0_SFT_ROWS" ] && [ -s "$REPO/$G0_SFT_ROWS" ] || die "the lane's SFT rows are missing or empty: $REPO/$G0_SFT_ROWS"
for file in "$SFT_SCRIPT" "$GRPO_SCRIPT" jinja-templates/gemma4/gemma4-reasoning-effort.jinja ft_gemma/jobs/make_g0_rows.py \
  "$SFT_CONFIG" "$GRPO_CONFIG"; do
  [ -f "$REPO/$file" ] || die "$REPO/$file is missing: the whole checkout was not staged"
done
if [ -e "$G0_DIR" ] && [ -n "$(ls -A "$G0_DIR" 2>/dev/null)" ]; then
  [ "$G0_OVERWRITE" = "1" ] || die "$G0_DIR exists and is not empty, so a stale verdict could pass for this run's. Remove it, or set G0_OVERWRITE=1"
  rm -rf "$G0_DIR"
fi
mkdir -p "$G0_DIR/data" "$ROOT/hf" "$ROOT/halo_data" "$ROOT/home" "$ROOT/tmp" "$ROOT/triton_cache" "$ROOT/inductor_cache" "$ROOT/xdg_cache"

GPU_LINE="$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -n1)" \
  || die "nvidia-smi did not answer"
GPU_COUNT="$(nvidia-smi --list-gpus | wc -l | tr -d '[:space:]')" || die "nvidia-smi did not list its GPUs"
GPU_NAME="$(json_safe "${GPU_LINE%%,*}")"
GPU_REST="${GPU_LINE#*,}"
GPU_DRIVER="$(json_safe "$(printf '%s' "${GPU_REST%%,*}" | tr -d '[:space:]')")"
GPU_MIB="$(printf '%s' "${GPU_LINE##*,}" | tr -dc '0-9')"
IMAGE_ID="$(docker image inspect --format '{{.Id}}' "$TRAIN_IMAGE" 2>/dev/null)" \
  || die "the Halo image $TRAIN_IMAGE is not on this host: the minute-1 canary pulls it"
IMAGE_ID="$(json_safe "$IMAGE_ID")"
STARTED="$(now)"
DEADLINE=$(( STARTED + G0_WALL_S ))
echo "G0 start $(date -u +%Y-%m-%dT%H:%M:%SZ) root=$ROOT repo=$REPO model=$MODEL revision=$MODEL_REVISION steps=$G0_STEPS wall_s=$G0_WALL_S peak_limit_mib=$G0_PEAK_MIB_LIMIT"
echo "GPU_INFO name=\"$GPU_NAME\" driver=$GPU_DRIVER memory_total_mib=$GPU_MIB gpus=$GPU_COUNT"
echo "IMAGE_ID $IMAGE_ID ($TRAIN_IMAGE)"

# ---- the containers --------------------------------------------------------------------------------------------
# Every writable path under ROOT; the checkout read-only at /workspace, as the kit's own launcher mounts it.
CONTAINER_ENV=(
  -e "HF_HOME=$ROOT/hf" -e "HF_DATASETS_CACHE=$ROOT/hf/datasets" -e "HALO_DATA_ROOT=$ROOT/halo_data"
  -e "HOME=$ROOT/home" -e "TMPDIR=$ROOT/tmp" -e "TRITON_CACHE_DIR=$ROOT/triton_cache"
  -e "TORCHINDUCTOR_CACHE_DIR=$ROOT/inductor_cache" -e "XDG_CACHE_HOME=$ROOT/xdg_cache"
  -e PYTHONDONTWRITEBYTECODE=1 -e TOKENIZERS_PARALLELISM=false
)
# The kit's single-GPU LoRA recipes launch with this allocator setting; the measured runs state it in G0.json.
TRAIN_ENV=(-e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
# Once the snapshot is downloaded, nothing inside a timed step touches the network: the trainers read it offline
# under `--network none`, so a missing file fails at once instead of downloading behind the clock.
OFFLINE_ENV=(-e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_DATASETS_OFFLINE=1)

# in_image NETWORK CAP_S NAME CMD...: a helper (no GPU) inside the image, under `timeout`. Its exit code is RC.
# NETWORK none is an offline helper; default is the one helper that needs the Hub, the model download.
export G0_MODEL="$MODEL" G0_MODEL_REVISION="$MODEL_REVISION"  # docker -e NAME forwards these two into the container
in_image() {
  local network="$1" cap="$2" name="$3" options=()
  shift 3
  [ "$network" = default ] || options=(--network "$network" "${OFFLINE_ENV[@]}")
  CONTAINERS+=("$name")
  set +e
  local t0=$SECONDS
  timeout --kill-after=20s "${cap}s" docker run --rm --pull never --name "$name" --shm-size=1g ${options[@]+"${options[@]}"} \
    "${CONTAINER_ENV[@]}" -e G0_MODEL -e G0_MODEL_REVISION -v "$REPO:/workspace:ro" -v "$ROOT:$ROOT" -w /workspace \
    "$TRAIN_IMAGE" "$@"
  RC=$?
  SECONDS_SPENT=$((SECONDS - t0))   # the seconds this helper actually took: G0.json and the timeout messages read it
  set -e
}

# The report helper, kept under g0/ so the manifest carries it.
cat > "$G0_DIR/g0_report.py" <<'PY'
"""g0.sh's report: one result.json per run, then G0.json and the verdict line. g0.sh runs it inside the Halo image.

    python g0_report.py summarize RUN_DIR NAME SCRIPT CONFIG RC SECONDS CAP_S BUDGET_S LIMIT_MIB [overrides...]
    python g0_report.py not-run RUN_DIR REASON          (the run's name is its folder's)
    python g0_report.py verdict G0_DIR FACTS_JSON LIMIT_MIB RUN [RUN...]
"""

import json
import re
import sys
from pathlib import Path

COMPLETED = "training completed successfully!"
QUOTE_WIDTH = 400


def read_logs(out: Path) -> str:
    """console.log beside Halo's own tee under log/, and the ckpt child's log/ where --output_dir now points."""
    paths = sorted(out.glob("*.log")) + sorted((out / "log").glob("*.log")) + sorted((out / "ckpt" / "log").glob("*.log"))
    return "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in paths)


def logged(text: str, key: str):
    """The last value a printed Trainer log line carries for ``key``. The HF Trainer prints its logs as a dict
    literal whose floats are quoted strings: {'loss': '4.869', 'peak_allocated_gb': '61.2'} (observed in the CPU
    rehearsal); JSON is accepted too."""
    found = re.findall(
        r"['\"]" + re.escape(key) + r"['\"]\s*:\s*['\"]?(-?[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)['\"]?(?=\s|,|$)",
        text,
    )
    return float(found[-1]) if found else None


def sampled(path: Path):
    """``(highest MiB nvidia-smi reported, samples read)`` from the sampler's ``epoch,mib`` lines."""
    if not path.is_file():
        return None, 0
    peak, count = None, 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.strip().split(",")
        if len(fields) == 2 and fields[1].isdigit():
            count += 1
            peak = max(peak or 0, int(fields[1]))
    return peak, count


def quote(text: str, pattern: str):
    """The first line matching ``pattern``, on one line and cut to QUOTE_WIDTH characters, or None."""
    found = re.search(r"^.*(?:" + pattern + r").*$", text, re.MULTILINE)
    return " ".join(found.group(0).split())[:QUOTE_WIDTH] if found else None


def tail(text: str, width: int = 300) -> list:
    """The last non-empty lines of a log, each cut to ``width`` characters."""
    lines = [" ".join(line.split())[:width] for line in text.splitlines() if line.strip()]
    return lines[-4:]


def write(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def summarize(argv: list) -> int:
    out, name = Path(argv[0]), argv[1]
    script, config, rc, seconds, cap, budget, limit = argv[2], argv[3], int(argv[4]), int(argv[5]), int(argv[6]), int(argv[7]), int(argv[8])
    overrides = argv[9:]
    text = read_logs(out)
    peak, samples = sampled(out / "mem_used_mib.csv")
    trainer_peak = logged(text, "peak_allocated_gb")
    trainer_run_peak = logged(text, "training_peak_allocated_gb")
    ended = re.search(r"training ended at step \d+ of \d+", text)
    signalled = (out / "signalled.txt").is_file()
    if rc == 124 or signalled or (rc == 137 and seconds >= cap - 2):
        status = "timed_out"
        reason = f"stopped by the clock after {seconds} s (cap {cap} s) with exit code {rc}"
    elif rc != 0:
        status, reason = "failed", f"exit code {rc}"
    elif COMPLETED not in text:
        status = "failed"
        reason = f"exit code 0 but no '{COMPLETED}' line ({ended.group(0) if ended else 'the log ends early'})"
    else:
        status, reason = "completed", ""
    result = {
        "name": name,
        "script": script,
        "config": config,
        "overrides": overrides,
        "budget_s": budget,
        "cap_s": cap,
        "exit_code": rc,
        "seconds": seconds,
        "status": status,
        "reason": reason,
        "completed_line": COMPLETED in text,
        "peak_mib_sampled": peak,
        "samples": samples,
        "trainer_peak_allocated_gb": trainer_peak,
        "trainer_training_peak_allocated_gb": trainer_run_peak,
        "sampled_under_limit": peak is not None and peak < limit,
        "trainer_under_limit": trainer_peak is not None and 0 < trainer_peak * 1024 < limit,
        "oom_line": quote(text, r"CUDA out of memory|OutOfMemoryError|cudaErrorMemoryAllocation"),
        "thin_margin_line": quote(text, r"peak allocated [0-9.]+ GiB is [0-9]+% of the device"),
        "log_tail": tail(text) if status != "completed" else [],
        "logs": sorted(path.relative_to(out.parent).as_posix() for path in list(out.glob("*.log")) + list((out / "log").glob("*.log")) + list((out / "ckpt" / "log").glob("*.log"))),
    }
    write(out / "result.json", result)
    return 0


def not_run(argv: list) -> int:
    out, reason = Path(argv[0]), argv[1]
    out.mkdir(parents=True, exist_ok=True)
    write(out / "result.json", {"name": out.name, "status": "not_run", "reason": reason})
    return 0


def verdict(argv: list) -> int:
    g0_dir, limit = Path(argv[0]), int(argv[2])
    facts = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    rows_path = g0_dir / "data" / "make_g0_rows.json"
    if rows_path.is_file():
        text = rows_path.read_text(encoding="utf-8")
        try:
            facts["data"]["make_g0_rows"] = json.loads(text)
        except ValueError:
            # A banner line before the JSON is not an error: take the first balanced object on the stdout.
            start = text.find("{")
            while start != -1:
                try:
                    facts["data"]["make_g0_rows"], _end = json.JSONDecoder().raw_decode(text, start)
                    break
                except ValueError:
                    start = text.find("{", start + 1)
    runs = []
    for name in argv[3:]:
        path = g0_dir / name / "result.json"
        runs.append(json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"name": name, "status": "not_run", "reason": "no result was recorded"})
    gib = limit / 1024
    problems, stopped, done = [], [], []
    download = facts["download"]
    if download["status"] == "timed_out":
        stopped.append(f"the model download stopped by its budget ({download['budget_s']} s) after {download['seconds']} s, so no run started")
    elif download["status"] != "completed":
        problems.append(f"the model download {download['status']} ({download['reason']})")
    for run in runs:
        name, status = run["name"], run["status"]
        if status == "not_run":
            stopped.append(f"{name} did not start ({run['reason']})")
        elif status == "timed_out":
            stopped.append(f"{name} {run['reason']}")
        elif status != "completed":
            detail = f": {run['oom_line']}" if run.get("oom_line") else f"; last log lines: {' | '.join(run.get('log_tail', []))}"
            problems.append(f"{name} {run['reason']}{detail}")
        else:
            done.append(name)
            trainer = run["trainer_peak_allocated_gb"]
            if trainer is None or trainer <= 0:
                problems.append(f"{name} completed but its log carries no measured peak_allocated_gb (last value {trainer}), so the trainer's peak is unknown")
            elif not run["trainer_under_limit"]:
                problems.append(f"{name} trainer peak {trainer} GiB is not under {gib:g} GiB")
            if run["peak_mib_sampled"] is None:
                problems.append(f"{name} completed but nvidia-smi sampled nothing")
            elif not run["sampled_under_limit"]:
                problems.append(f"{name} sampled peak {run['peak_mib_sampled']} MiB is not under {limit} MiB ({gib:g} GiB)")
    if problems:
        outcome = "FAIL"
        reason = "; ".join(problems + stopped)
    elif stopped:
        outcome = "PARTIAL"
        reason = "; ".join(stopped) + (f"; completed: {', '.join(done)}" if done else "; nothing completed")
    else:
        outcome = "PASS"
        reason = f"{len(done)} of {len(runs)} runs exited 0, completed and peaked under {gib:g} GiB: " + "; ".join(
            f"{run['name']} sampled peak {run['peak_mib_sampled']} MiB, trainer peak {run['trainer_peak_allocated_gb']} GiB"
            for run in runs
        )
    facts.update(verdict=outcome, reason=reason, runs=runs)
    write(g0_dir / "G0.json", facts)
    print(f"G0_VERDICT {outcome} {reason}")
    return 0


if __name__ == "__main__":
    sys.exit({"summarize": summarize, "not-run": not_run, "verdict": verdict}[sys.argv[1]](sys.argv[2:]))
PY

# ---- 1. the rows: the lane's SFT slice, and the offline-GRPO groups with full-length filler ----------------------
# G0_FILL_CHARS pads each prompt and completion of the GRPO file so that the caps (a 512-token prompt, a 1536-token
# completion) sit on rows that reach them. The SFT slice keeps the lane's rows as written: SFT packs them.
in_image none "$G0_BUDGET_DATA_S" g0-rows python ft_gemma/jobs/make_g0_rows.py \
  --sft-in "/workspace/$G0_SFT_ROWS" --sft-out "$G0_DIR/data/g0_sft_slice.jsonl" --grpo-out "$G0_DIR/data/g0_grpo_rows.jsonl" \
  --rows "$G0_GROUP_ROWS" --sft-rows "$G0_SFT_SLICE_ROWS" --fill-chars "$G0_FILL_CHARS" \
  > "$G0_DIR/data/make_g0_rows.json" 2> "$G0_DIR/data/make_g0_rows.err"
DATA_SECONDS="$SECONDS_SPENT"
[ "$RC" -eq 0 ] || die "make_g0_rows.py did not finish (rc $RC) after $DATA_SECONDS s. Its last error lines: $(tail -n 2 "$G0_DIR/data/make_g0_rows.err" | cut -c1-300). Its last output: $(tail -c 400 "$G0_DIR/data/make_g0_rows.json")"
[ -s "$G0_DIR/data/g0_sft_slice.jsonl" ] && [ -s "$G0_DIR/data/g0_grpo_rows.jsonl" ] || die "make_g0_rows.py wrote an empty file"
echo "G0 step data seconds=$DATA_SECONDS: $(tr -d '\n ' < "$G0_DIR/data/make_g0_rows.json" | cut -c1-400)"
echo "G0 wall_left_after_data=$(left)"

# ---- 2. the base model at its pinned revision, once, before any run is timed --------------------------------------
# The one step with the network. The trainers then read the snapshot offline.
in_image default "$G0_BUDGET_DOWNLOAD_S" g0-download python -c '
import json, os, pathlib
from huggingface_hub import snapshot_download
path = pathlib.Path(snapshot_download(os.environ["G0_MODEL"], revision=os.environ["G0_MODEL_REVISION"]))
size = sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
print(json.dumps({"snapshot": str(path), "bytes": size}))
' > "$G0_DIR/download.json" 2> "$G0_DIR/download.log"
DL_RC="$RC"
DL_SECONDS="$SECONDS_SPENT"
DL_STATUS="completed"
DL_REASON=""
# An empty download.json (the download failed or its budget stopped it) makes grep find nothing: under pipefail that
# pipeline's status is 1, and a command substitution in an assignment carries that status, so the assignment would end
# the script before the verdict. `|| true` keeps the step's own rc in DL_RC and lets the case below decide.
DL_SNAPSHOT="$(grep -o '"snapshot": "[^"]*"' "$G0_DIR/download.json" | tail -n1 | cut -d'"' -f4 || true)"
DL_BYTES="$(grep -o '"bytes": [0-9]*' "$G0_DIR/download.json" | tail -n1 | cut -d':' -f2 | tr -d '[:space:]' || true)"
case "$DL_RC" in
  0)
    [ -n "$DL_SNAPSHOT" ] || { DL_STATUS="failed"; DL_REASON="exit code 0 but no snapshot path was printed"; }
    ;;
  124 | 137)
    DL_STATUS="timed_out"
    DL_REASON="stopped by its budget after $DL_SECONDS s (exit code $DL_RC)"
    ;;
  *)
    DL_STATUS="failed"
    # json_safe takes its STRING as a positional argument; it never reads standard input, so a pipeline cannot feed it.
# The grep is a command substitution passed as the argument, with `|| true` so a non-matching grep cannot trip pipefail.
DL_REASON="exit code $DL_RC: $(json_safe "$(grep -m1 -E 'Error|error|Exception' "$G0_DIR/download.log" | cut -c1-300 || true)")"
    ;;
esac
echo "G0 step download status=$DL_STATUS seconds=$DL_SECONDS bytes=${DL_BYTES:-0} snapshot=${DL_SNAPSHOT:-none}"
if [ "$DL_STATUS" != "completed" ]; then
  for name in "${RUNS[@]}"; do
    in_image none 60 "g0-notrun-$name" python "$G0_DIR/g0_report.py" not-run "$G0_DIR/$name" "the model snapshot was not ready ($DL_STATUS)"
  done
fi

# ---- 3. the runs ----------------------------------------------------------------------------------------------------
# run_one NAME BUDGET_S SCRIPT CONFIG OVERRIDES...: a trainer run under its own cap and the wall clock.
run_one() {
  local name="$1" budget="$2" script="$3" config="$4" out cap remain sampler started
  shift 4
  out="$G0_DIR/$name"
  mkdir -p "$out"
  remain="$(left)"
  if [ "$remain" -lt "$G0_MIN_START_S" ]; then
    in_image none 60 "g0-notrun-$name" python "$G0_DIR/g0_report.py" not-run "$out" "the wall clock had $remain s left when it was due (G0_MIN_START_S=$G0_MIN_START_S)"
    echo "G0 run $name: not run, $remain s of wall clock left"
    return 0
  fi
  cap="$budget"
  [ "$cap" -le "$remain" ] || cap="$remain"
  # The sampler: the device's used memory, every G0_SAMPLE_S seconds, into its own log.
  sampler="$(
    while :; do
      echo "$(now),$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -dc '0-9')" >> "$out/mem_used_mib.csv" || true
      sleep "$G0_SAMPLE_S"
    done </dev/null >/dev/null 2>&1 &
    echo $!
  )"
  CONTAINERS+=("g0-$name")
  echo "G0 run $name: starting (cap $cap s, $remain s of wall clock left): python $script $config $*"
  started="$(now)"
  SIGNALLED=0
  set +e
  timeout --kill-after=20s "${cap}s" docker run --rm --pull never --gpus all --name "g0-$name" --network none --shm-size=1g \
    "${OFFLINE_ENV[@]}" "${CONTAINER_ENV[@]}" "${TRAIN_ENV[@]}" -v "$REPO:/workspace:ro" -v "$ROOT:$ROOT" -w /workspace \
    "$TRAIN_IMAGE" python "$script" "$config" "$@" > "$out/console.log" 2>&1 < /dev/null &
  TRAINER_PID=$!
  wait "$TRAINER_PID"
  RC=$?
  set -e
  TRAINER_PID=""
  SECONDS_SPENT=$(( $(now) - started ))
  [ "$SIGNALLED" = 1 ] && echo "TERM from the stage script after $SECONDS_SPENT s" > "$out/signalled.txt"
  [ "$SIGNALLED" = 1 ] && STOPPED_BY_SIGNAL=1
  kill "$sampler" 2>/dev/null || true
  docker rm -f "g0-$name" >/dev/null 2>&1 || true
  in_image none 120 "g0-report-$name" python "$G0_DIR/g0_report.py" summarize "$out" "$name" "$script" "$config" \
    "$RC" "$SECONDS_SPENT" "$cap" "$budget" "$G0_PEAK_MIB_LIMIT" "$@"
  [ "$RC" -eq 0 ] || die "the report of run $name failed (rc $RC): $(tail -n 3 "$G0_DIR/$name/console.log" | cut -c1-200)"
  echo "G0 run $name: exit_code=$(grep -o '"exit_code": [0-9]*' "$out/result.json" | cut -d':' -f2 | tr -d ' ') seconds=$SECONDS_SPENT status=$(grep -o '"status": "[a-z_]*"' "$out/result.json" | cut -d':' -f2 | tr -d ' "') peak_mib_sampled=$(grep -o '"peak_mib_sampled": [0-9a-z]*' "$out/result.json" | cut -d':' -f2) trainer_peak_allocated_gb=$(grep -o '"trainer_peak_allocated_gb": [0-9a-z.]*' "$out/result.json" | cut -d':' -f2) wall_left=$(left)"
}

if [ "$DL_STATUS" = "completed" ]; then
  run_one sft_512 "$G0_BUDGET_SFT512_S" "$SFT_SCRIPT" "$SFT_CONFIG" \
    "--max_length=512" "--max_steps=$G0_STEPS" "--output_dir=$G0_DIR/sft_512/ckpt"
  if [ "$STOPPED_BY_SIGNAL" = 0 ]; then
    run_one sft_2048 "$G0_BUDGET_SFT2048_S" "$SFT_SCRIPT" "$SFT_CONFIG" \
      "--max_length=2048" "--max_steps=$G0_STEPS" "--output_dir=$G0_DIR/sft_2048/ckpt"
  fi
  if [ "$STOPPED_BY_SIGNAL" = 0 ]; then
    run_one grpo_2048 "$G0_BUDGET_GRPO2048_S" "$GRPO_SCRIPT" "$GRPO_CONFIG" \
      "--max_prompt_length=512" "--max_completion_length=1536" "--max_steps=$G0_STEPS" "--output_dir=$G0_DIR/grpo_2048/ckpt"
  fi
  if [ "$STOPPED_BY_SIGNAL" = 1 ]; then
    # The stage script's TERM stopped a run: nothing more starts, and what is left is recorded as not run.
    for name in "${RUNS[@]}"; do
      [ -f "$G0_DIR/$name/result.json" ] || in_image none 60 "g0-notrun-$name" python "$G0_DIR/g0_report.py" not-run "$G0_DIR/$name" "not started: the stage script stopped the job with a signal"
    done
  fi
fi

# ---- 4. the facts, G0.json, the manifest and the verdict --------------------------------------------------------------
WALL_SECONDS=$(( $(now) - STARTED ))
cat > "$G0_DIR/facts.json" <<EOF
{"gate": "G0", "track": "ft-gemma", "design": "DESIGN_OF_RECORD.md, sections 5 and 8",
 "model": "$(json_safe "$MODEL")", "model_revision": "$(json_safe "$MODEL_REVISION")",
 "gpu": {"name": "$GPU_NAME", "driver": "$GPU_DRIVER", "memory_total_mib": ${GPU_MIB:-0}, "count": ${GPU_COUNT:-0}},
 "image": "$(json_safe "$TRAIN_IMAGE")", "image_id": "$IMAGE_ID",
 "wall_seconds": $WALL_SECONDS, "wall_budget_s": $G0_WALL_S, "steps": $G0_STEPS, "peak_limit_mib": $G0_PEAK_MIB_LIMIT,
 "budgets_s": {"data": $G0_BUDGET_DATA_S, "download": $G0_BUDGET_DOWNLOAD_S, "sft_512": $G0_BUDGET_SFT512_S, "sft_2048": $G0_BUDGET_SFT2048_S, "grpo_2048": $G0_BUDGET_GRPO2048_S},
 "data": {"sft_rows": "$(json_safe "/workspace/$G0_SFT_ROWS")", "sft_slice_rows": $G0_SFT_SLICE_ROWS, "group_rows": $G0_GROUP_ROWS, "group_size": 8, "gold_per_group": 3, "wrong_per_group": 5, "fill_chars": $G0_FILL_CHARS, "seconds": $DATA_SECONDS},
 "download": {"status": "$DL_STATUS", "seconds": $DL_SECONDS, "budget_s": $G0_BUDGET_DOWNLOAD_S, "bytes": ${DL_BYTES:-0}, "reason": "$(json_safe "$DL_REASON")", "snapshot": "$(json_safe "${DL_SNAPSHOT:-none}")"},
 "launch": "python <script> <config> <overrides> inside the image: one process, no torchrun",
 "run_settings": {"network": "none", "HF_HUB_OFFLINE": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "sample_seconds": $G0_SAMPLE_S, "sampler": "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"},
 "memory_note": "sampled: the whole device every 2 s, a lower bound of the device peak. trainer: EfficiencyCallback's peak_allocated_gb and training_peak_allocated_gb, the allocator's peak in GiB, logged at the steps after the two warm-up steps, so with 3 steps only at step 3"}
EOF
CONTAINERS+=("g0-verdict")
VERDICT="$(docker run --rm --pull never --name g0-verdict --network none -v "$ROOT:$ROOT" "$TRAIN_IMAGE" \
  python "$G0_DIR/g0_report.py" verdict "$G0_DIR" "$G0_DIR/facts.json" "$G0_PEAK_MIB_LIMIT" "${RUNS[@]}")" \
  || die "G0.json could not be written (rc $?): $(tail -n 3 "$G0_DIR/facts.json")"
( cd "$ROOT" && find g0 -type f ! -name LANE_MANIFEST.txt -print0 | sort -z | xargs -r -0 sha256sum > LANE_MANIFEST.txt )
echo "G0 wall_seconds=$WALL_SECONDS manifest=$ROOT/LANE_MANIFEST.txt files=$(wc -l < "$ROOT/LANE_MANIFEST.txt")"
echo "$VERDICT"
# Stopped by the stage script's TERM: the verdict above says what completed, and the exit says the job was cut short.
[ "$STOPPED_BY_SIGNAL" = 0 ] || exit 143
