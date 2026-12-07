#!/usr/bin/env bash
# ops_evidence_v1 -- reproduce.sh
#
# ONE command from a clean checkout (AGENTS.md:86-95). It reproduces the submitted checkpoint with the AS-RUN commands and
# the as-run configs, unchanged:
#   1. the published, hash-verified dataset (public, anonymous) -> $SCRATCH/data   (outside the repository tree)
#   2. light SFT warm start, 1 GPU:  halo launch sft  configs/sft_qwen3_4b_ops_light.yaml          -> checkpoint-12
#   3. online Det-GRPO, 2 GPUs:     vLLM server container (vllm image) + halo launch grpo/online  -> checkpoint-25
#      configs/grpo_qwen3_4b_ops_det_v3_test.yaml -- --vllm_server_host=127.0.0.1 --vllm_server_port=$PORT
#
# WHERE IT RUNS (stated, not assumed): on the node's host, with docker, as in Halo's own flow -- its cookbooks start the
# rollout server from the host and `halo launch` runs Halo inside the trainer image (human-docs/cookbooks/README.md:130;
# agent-docs/infrastructure/rollout-servers.md "Running it"). It does NOT run inside a Halo container (no docker there).
# Needs 2x Hopper/Blackwell GPUs (server on 0, trainer on 1). Installs nothing (AGENTS.md:92). Writes only under $SCRATCH
# (AGENTS.md:93). Needs no token; logging is off in both configs (report_to: []).
#
#   bash ops_evidence_v1/reproduce.sh                 run everything above
#   bash ops_evidence_v1/reproduce.sh --preflight     check everything, print the exact commands, launch nothing, create nothing
#   bash ops_evidence_v1/reproduce.sh --eval          after training: the judge-facing eval on the new checkpoint (1 GPU)
# Overridable: TRAIN_IMAGE, VLLM_IMAGE (public ECR tags; Blackwell nodes use :blackwell-1.3.0 for the trainer), PORT, SCRATCH.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"      # the directory that holds pipeline/ (ops_evidence_v1 in the repo)
PIPE="$HERE/pipeline"
VLLM_IMAGE="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}"
TRAIN_IMAGE="${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
PORT="${PORT:-8000}"
DATA_URL="https://huggingface.co/datasets/RoosterCogburn77/ops-evidence-v1/resolve/main/"
SFT_CFG="/pipeline/configs/sft_qwen3_4b_ops_light.yaml"
GRPO_CFG="/pipeline/configs/grpo_qwen3_4b_ops_det_v3_test.yaml"
SFT_OUT="/outputs/checkpoints/sft-qwen3-4b-ops-light-v2"      # output_dir in sft_qwen3_4b_ops_light.yaml
GRPO_OUT="/outputs/checkpoints/grpo-det-v3-light12-v2"        # output_dir in grpo_qwen3_4b_ops_det_v3_test.yaml
WARM="$SFT_OUT/checkpoint-12"                                  # model_name_or_path in the GRPO config
CKPT_SIZE=8044982080                                           # model.safetensors bytes of every checkpoint in the bucket
PREFLIGHT=0; EVAL=0; IN_CONTAINER=0; PULL=1
for a in "$@"; do case "$a" in
  --preflight) PREFLIGHT=1;; --eval) EVAL=1;; --in-container) IN_CONTAINER=1;; --no-pull) PULL=0;;
  *) echo "unknown argument: $a" >&2; exit 2;;
esac; done
SCRATCH="${SCRATCH:-$(mktemp -u "${TMPDIR:-/tmp}/ops_evidence_scratch.XXXXXX")}"   # -u: a name, nothing created
DATA="$SCRATCH/data"
FAILS=0
say() { printf '%s\n' "$*"; }
check() { local st="$1"; shift; printf '  [%s] %s\n' "$st" "$*"; [ "$st" = FAIL ] && FAILS=$((FAILS+1)); return 0; }
have() { command -v "$1" >/dev/null 2>&1; }
MOUNTS=(-v "$PIPE":/pipeline:ro -v "$DATA":/pipeline/data:ro -v "$SCRATCH":/outputs)   # the repo read-only; data and outputs under scratch

say "=== ops_evidence_v1 reproduce.sh -- preflight ==="
say "repo dir: $HERE | scratch (/outputs, /pipeline/data): $SCRATCH | mode: $([ $PREFLIGHT = 1 ] && echo PREFLIGHT || echo RUN)"
if [ "$IN_CONTAINER" = 1 ]; then say "  (inside a container: docker, GPU, port and image checks are skipped by design)"; fi

# 1. docker on the host (the stated requirement)
if [ "$IN_CONTAINER" = 1 ]; then check SKIP "docker: not applicable inside a container"
elif have docker && docker info >/dev/null 2>&1; then check PASS "docker $(docker version --format '{{.Server.Version}}' 2>/dev/null) reachable on the host"
else check FAIL "docker not found or daemon unreachable -- this script runs on the node's host (see the header), not inside a Halo container"; fi

# 2. GPUs
NGPU=0; if have nvidia-smi; then NGPU="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"; fi
if [ "$IN_CONTAINER" = 1 ]; then check SKIP "GPUs: not applicable inside a container (the host needs 2)"
elif [ "${NGPU:-0}" -ge 2 ]; then check PASS "GPUs: $NGPU (need 2: server on 0, trainer on 1)"
else check FAIL "GPUs: found $NGPU, need 2 Hopper/Blackwell"; fi

# 3. images
for img in "$VLLM_IMAGE" "$TRAIN_IMAGE"; do
  if [ "$IN_CONTAINER" = 1 ]; then check SKIP "image $img: not applicable inside a container"; continue; fi
  if docker image inspect "$img" >/dev/null 2>&1; then check PASS "image $img present"
  elif [ "$PULL" = 1 ]; then check NOTE "image $img not present locally -- the run pulls it (public ECR)"
  else check FAIL "image $img not present and --no-pull given"; fi
done

# 4. configs and the paths they name
for c in "$PIPE/configs/$(basename "$SFT_CFG")" "$PIPE/configs/$(basename "$GRPO_CFG")" "$PIPE/data/sha256.txt" "$PIPE/data/sha256.json"; do
  [ -f "$c" ] && check PASS "$(basename "$c") present" || check FAIL "$c missing"
done
if [ -f "$PIPE/configs/$(basename "$GRPO_CFG")" ]; then
  grep -q "^model_name_or_path: $WARM$" "$PIPE/configs/$(basename "$GRPO_CFG")" && check PASS "GRPO config warm-start path = $WARM" || check FAIL "GRPO config model_name_or_path is not $WARM"
  grep -q "^dataset: /pipeline/data/grpo_train_v3.jsonl$" "$PIPE/configs/$(basename "$GRPO_CFG")" && check PASS "GRPO config dataset = /pipeline/data/grpo_train_v3.jsonl" || check FAIL "GRPO config dataset path differs"
  grep -q "^report_to: \[\]$" "$PIPE/configs/$(basename "$GRPO_CFG")" && check PASS "GRPO config report_to: [] (no logging service)" || check FAIL "GRPO config logs to a service"
  grep -q "^report_to: \[\]$" "$PIPE/configs/$(basename "$SFT_CFG")" && check PASS "SFT config report_to: [] (no logging service)" || check FAIL "SFT config logs to a service"
fi

# 5. the data: whatever $SCRATCH/data already holds is hash-checked; the run fetches the rest (anonymous) and re-verifies all
if [ -f "$PIPE/data/sha256.txt" ]; then
  PRESENT=0; while read -r h f; do [ -f "$DATA/$f" ] && [ "$(sha256sum "$DATA/$f" | cut -d' ' -f1)" = "$h" ] && PRESENT=$((PRESENT+1)); done < "$PIPE/data/sha256.txt"
  TOTAL="$(wc -l < "$PIPE/data/sha256.txt" | tr -d ' ')"
  check NOTE "data: $PRESENT of $TOTAL published files verified in $DATA; the run fetches the rest from $DATA_URL (anonymous) into scratch, never into the repo"
fi

# 6. port
if [ "$IN_CONTAINER" = 1 ]; then check SKIP "port $PORT: not applicable inside a container"
elif (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then exec 3>&- 3<&-; check FAIL "port $PORT already in use (the vLLM server needs it)"
else check PASS "port $PORT free"; fi

# 7. scratch (created only by a run; the preflight leaves nothing behind)
if [ -d "$SCRATCH" ]; then
  FREE_GB="$(df -BG "$SCRATCH" | awk 'NR==2{gsub("G","",$4); print $4}')"
  if [ "${FREE_GB:-0}" -ge 60 ]; then check PASS "scratch $SCRATCH exists: ${FREE_GB} GB free (need 60)"; else check FAIL "scratch $SCRATCH exists: ${FREE_GB} GB free, need 60"; fi
  if [ -n "$(ls -A "$SCRATCH/checkpoints" 2>/dev/null)" ]; then check FAIL "scratch checkpoints dir not empty (Halo refuses a non-empty output_dir): $SCRATCH/checkpoints"
  else check PASS "scratch checkpoints dir empty"; fi
else
  PARENT="$(dirname "$SCRATCH")"; FREE_GB="$(df -BG "$PARENT" | awk 'NR==2{gsub("G","",$4); print $4}')"
  [ "${FREE_GB:-0}" -ge 60 ] && check PASS "scratch $SCRATCH will be created under $PARENT: ${FREE_GB} GB free (need 60)" || check FAIL "scratch parent $PARENT: ${FREE_GB} GB free, need 60"
fi

# 8. the plan: the exact commands
RUN_SFT=(docker run --rm --gpus all --network=host --ipc=host -e CUDA_VISIBLE_DEVICES=0 -e HF_HOME=/outputs/hf
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${MOUNTS[@]}" "$TRAIN_IMAGE" bash -lc "halo launch sft $SFT_CFG && ls -lh $WARM")
RUN_SRV=(docker run -d --name "ops-vllm-$$" --gpus all --network=host --ipc=host -e CUDA_VISIBLE_DEVICES=0   # no --rm: a crashed server keeps its logs for `docker logs`; the trap and the post-training rm remove it
  -e VLLM_SERVER_DEV_MODE=1 -e HF_HOME=/outputs/hf -v "$SCRATCH":/outputs "$VLLM_IMAGE" "$WARM" --port "$PORT" --dtype auto
  --weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching)
RUN_TRN=(docker run --rm --gpus all --network=host --ipc=host -e CUDA_VISIBLE_DEVICES=1 -e HF_HOME=/outputs/hf
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HALO_DATASET_NUM_PROC=1 "${MOUNTS[@]}" "$TRAIN_IMAGE"
  bash -lc "halo launch grpo/online $GRPO_CFG -- --vllm_server_host=127.0.0.1 --vllm_server_port=$PORT")
RUN_EVAL=(docker run --rm --gpus all --network=host --ipc=host -e CUDA_VISIBLE_DEVICES=0 -e HF_HOME=/outputs/hf "${MOUNTS[@]}"
  --entrypoint python3 "$VLLM_IMAGE" /pipeline/eval_model_cli.py "--arm" "v3=$GRPO_OUT/checkpoint-25" --suites ood120,cf40 --seeds 42
  --data-dir /pipeline/data --out-dir /outputs/eval/repro --compare-against v3)
say "--- the commands (as run on HF Jobs; /outputs and /pipeline/data = $SCRATCH) ---"
say "SFT:     ${RUN_SFT[*]}"; say "SERVER:  ${RUN_SRV[*]}"; say "TRAINER: ${RUN_TRN[*]}"; say "EVAL:    ${RUN_EVAL[*]}"
say "--- preflight: $FAILS failed check(s); nothing created, nothing launched ---"
[ "$PREFLIGHT" = 1 ] && exit $([ "$FAILS" -eq 0 ] && echo 0 || echo 1)

# ---- run -----------------------------------------------------------------------------------------------------------
[ "$IN_CONTAINER" = 0 ] && have docker && docker info >/dev/null 2>&1 || { say "docker is required on the host (see the header)" >&2; exit 2; }
mkdir -p "$SCRATCH/checkpoints" "$SCRATCH/hf" "$DATA"
SRV="ops-vllm-$$"
say "=== 1/3 data -> $DATA ==="
while read -r h f; do
  if [ -f "$DATA/$f" ] && [ "$(sha256sum "$DATA/$f" | cut -d' ' -f1)" = "$h" ]; then say "  ok    $f"; else
    say "  fetch $f"; curl -fsSL --retry 3 -o "$DATA/$f" "$DATA_URL$f"; fi
done < "$PIPE/data/sha256.txt"
( cd "$DATA" && sha256sum -c "$PIPE/data/sha256.txt" --quiet ) && say "  every file matches the published sha256.txt" || { say "HASH MISMATCH after fetch" >&2; exit 3; }

say "=== 2/3 SFT warm start (1 GPU, 18 steps) ==="
"${RUN_SFT[@]}"
[ -f "$SCRATCH/checkpoints/sft-qwen3-4b-ops-light-v2/checkpoint-12/model.safetensors" ] || { say "SFT checkpoint-12 missing" >&2; exit 3; }

say "=== 3/3 online GRPO (server on GPU 0, trainer on GPU 1, 25 steps) ==="
trap 'docker rm -f "$SRV" >/dev/null 2>&1 || true' EXIT INT TERM      # the server container never outlives this script
"${RUN_SRV[@]}"
T0=$SECONDS
while :; do
  [ "$(docker inspect -f '{{.State.Running}}' "$SRV" 2>/dev/null)" = "true" ] || { say "vLLM server container exited early:" >&2; docker logs --tail 40 "$SRV" >&2 || true; exit 3; }
  curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null && break
  [ $((SECONDS - T0)) -ge 600 ] && { say "vLLM server not ready after 10 min" >&2; docker logs --tail 40 "$SRV" >&2; exit 3; }
  sleep 5
done
say "  server ready after $((SECONDS - T0)) s: $(curl -sf "http://127.0.0.1:$PORT/v1/models" | head -c 200)"
set +e; "${RUN_TRN[@]}"; RC=$?; set -e
docker rm -f "$SRV" >/dev/null 2>&1 || true
[ "$RC" = 0 ] || { say "trainer exited $RC" >&2; exit "$RC"; }
SZ="$(stat -c %s "$SCRATCH/checkpoints/grpo-det-v3-light12-v2/checkpoint-25/model.safetensors" 2>/dev/null || echo 0)"
[ "$SZ" = "$CKPT_SIZE" ] && say "  checkpoint-25/model.safetensors: $SZ bytes (as run)" || { say "checkpoint-25 missing or $SZ bytes, expected $CKPT_SIZE" >&2; exit 3; }

if [ "$EVAL" = 1 ]; then say "=== eval (--eval) ==="; "${RUN_EVAL[@]}"; else
  say "checkpoint: $SCRATCH/checkpoints/grpo-det-v3-light12-v2/checkpoint-25"
  say "eval: re-run with --eval, or the manifest's finetune.eval_command against a served endpoint"; fi
say "=== done ==="
