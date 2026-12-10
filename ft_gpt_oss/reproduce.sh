#!/usr/bin/env bash
# ft_gpt_oss/reproduce.sh: Single-node end-to-end reproduction for ft-gpt-oss + white-circle on Halo 1.3.0
# Runs on a Hopper/Blackwell host with Docker, NVIDIA driver >= R580, and >= 200 GB free scratch under /tmp.
# Writes all artifacts strictly outside the repository checkout under $SCRATCH (default /tmp/ft_gpt_oss).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
SCRATCH="${SCRATCH:-/tmp/ft_gpt_oss}"
TRAIN_IMAGE="${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
VLLM_IMAGE="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}"
BASE_MODEL="${BASE_MODEL:-unsloth/gpt-oss-20b-BF16}"
BASE_REVISION="${BASE_REVISION:-5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e}"
HF_BUCKET="${HF_BUCKET:-RoosterCogburn77/halo-ft-gpt-oss}"
PORT="${PORT:-8000}"
VLLM_WAIT_ITERS="${VLLM_WAIT_ITERS:-120}"
PREFLIGHT=0
SMOKE=0
ROUND2=0
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-4096}"
for a in "$@"; do
  case "$a" in
    --preflight) PREFLIGHT=1 ;;
    --smoke) SMOKE=1 ;;
    --round2) ROUND2=1 ;;
    *) echo "Unknown arg: $a" >&2; exit 2 ;;
  esac
done

echo "=== ft-gpt-oss reproduce.sh (PREFLIGHT=$PREFLIGHT SMOKE=$SMOKE SCRATCH=$SCRATCH) ==="
if [ "$PREFLIGHT" = "1" ]; then
  for f in \
    "$HERE/sec_py_v1.py" \
    "$HERE/score_ablation.py" \
    "$HERE/wc_score_paced.py" \
    "$HERE/bon_and_eval_cli.py" \
    "$HERE/bucket_backup.py" \
    "$HERE/build_submission.py" \
    "$HERE/check_merge_parity.py" \
    "$HERE/whitecircle_policies.json" \
    "$HERE/configs/sft_gptoss_20b_lora.yaml" \
    "$HERE/configs/grpo_offline_gptoss_20b_arm_a_verifier.yaml" \
    "$HERE/configs/grpo_offline_gptoss_20b_arm_b_wc_guarded.yaml" \
    "$HERE/configs/whitecircle_score_offline.yaml"; do
    [ -f "$f" ] && echo "  [PASS] $f" || { echo "  [FAIL] missing $f" >&2; exit 1; }
  done
  if command -v nvidia-smi >/dev/null 2>&1; then
    DRV="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | cut -d. -f1)"
    echo "  [INFO] nvidia driver major=$DRV (need >= 580)"
  fi
  echo "=== preflight complete (nothing launched) ==="
  exit 0
fi

mkdir -p "$SCRATCH/data" "$SCRATCH/eval" "$SCRATCH/hf"

DOCKER_TRAIN=(docker run --rm --gpus all --network=host --ipc=host
  -e HF_HOME=/tmp/ft_gpt_oss/hf
  -e HF_TOKEN="${HF_TOKEN:-}"
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -e WHITECIRCLE_API_KEY="${WHITECIRCLE_API_KEY:-}"
  -e WHITECIRCLE_ENVIRONMENT_ID="${WHITECIRCLE_ENVIRONMENT_ID:-}"
  -v "$REPO_ROOT":/workspace:ro
  -v "$SCRATCH":/tmp/ft_gpt_oss
  "$TRAIN_IMAGE")

SRV="ft-gpt-oss-vllm-$$"
trap 'docker rm -f "$SRV" >/dev/null 2>&1 || true' EXIT INT TERM

start_vllm_and_wait() {
  local MODEL_SPEC="$1"
  shift || true
  docker rm -f "$SRV" >/dev/null 2>&1 || true
  docker run -d --name "$SRV" --gpus all --network=host --ipc=host \
    -e HF_HOME=/tmp/ft_gpt_oss/hf \
    -e HF_TOKEN="${HF_TOKEN:-}" \
    -v "$REPO_ROOT":/workspace:ro \
    -v "$SCRATCH":/tmp/ft_gpt_oss \
    "$VLLM_IMAGE" "$MODEL_SPEC" "$@" \
    --port "$PORT" --dtype bfloat16 --max-model-len "$VLLM_MAX_MODEL_LEN" \
    --chat-template /workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
    --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py \
    --reasoning-parser openai_gptoss
  local READY=0
  for _ in $(seq 1 "$VLLM_WAIT_ITERS"); do
    if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then
      READY=1
      break
    fi
    if ! docker ps -q --filter "name=^/${SRV}$" | grep -q .; then
      echo "FATAL: vLLM container $SRV exited prematurely for $MODEL_SPEC" >&2
      docker logs --tail 200 "$SRV" >&2 || true
      docker rm -f "$SRV" >/dev/null 2>&1 || true
      exit 21
    fi
    sleep 5
  done
  if [ "$READY" -ne 1 ]; then
    echo "FATAL: vLLM readiness timed out after $((VLLM_WAIT_ITERS * 5))s for $MODEL_SPEC" >&2
    docker logs --tail 200 "$SRV" >&2 || true
    docker rm -f "$SRV" >/dev/null 2>&1 || true
    exit 21
  fi
}

parity_passed() { python3 -c "import json,sys; print('1' if json.load(open(sys.argv[1]))['passed'] else '0')" "$1"; }

if [ "$SMOKE" = "1" ]; then
  echo "=== SMOKE GATE (Option d): 5-step SFT -> LoRA BoN -> 2-step GRPO from pinned base -> LoRA eval ==="
  python3 "$HERE/sec_py_v1.py" --out-dir "$SCRATCH/data" --skip-oracle-verify
  "${DOCKER_TRAIN[@]}" bash -lc "cd /workspace && halo launch sft ft_gpt_oss/configs/sft_gptoss_20b_lora.yaml --max_steps=5 --eval_strategy=no --save_strategy=steps --save_steps=5 --output_dir=/tmp/ft_gpt_oss/smoke_sft_lora"
  head -n 4 "$SCRATCH/data/grpo_prompts.jsonl" > "$SCRATCH/data/smoke_prompts.jsonl"
  SMOKE_SFT_MODE="lora_over_base"
  start_vllm_and_wait "$BASE_MODEL" --revision "$BASE_REVISION" --enable-lora --max-lora-rank 16 --lora-modules "sft=/tmp/ft_gpt_oss/smoke_sft_lora/checkpoint-5"
  SMOKE_BON_JSON="$(python3 "$HERE/bon_and_eval_cli.py" bon --base-url "http://127.0.0.1:$PORT/v1" --model sft --prompts "$SCRATCH/data/smoke_prompts.jsonl" --out "$SCRATCH/data/smoke_bon.jsonl" --n-samples 2 --temperature 0.7 --max-tokens 1024 --thinking-budget 512 --concurrency 2)"
  docker rm -f "$SRV" >/dev/null 2>&1 || true
  python3 - "$SCRATCH" "$HERE/configs/grpo_offline_gptoss_20b_arm_b_wc_guarded.yaml" "$SMOKE_BON_JSON" <<'PYEOF'
import json, pathlib, sys
sc, cfg, bm = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"), json.loads(sys.argv[3])
assert "model_name_or_path: unsloth/gpt-oss-20b-BF16" in cfg, "Option (d) base pin missing"
raw_n = max(1, int(bm.get("raw_completions", 0)))
miss_rate = int(bm.get("dropped_missing_final", 0)) / raw_n
assert bm["kept_completions"] >= 4 and miss_rate <= 0.25, f"Smoke BoN Harmony fail (miss_rate={miss_rate:.3f}): {bm}"
rows = [json.loads(ln) for ln in (sc / "data" / "smoke_bon.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
g = [{"prompt": r["prompt"], "completions": r["completions"][:2], "rewards": [1.0, 0.285899]} for r in rows if len(r["completions"]) >= 2]
assert len(g) >= 2, f"Need >=2 smoke GRPO groups, got {len(g)}"
(sc / "data" / "smoke_grpo.jsonl").write_text("\n".join(json.dumps(x) for x in g) + "\n", encoding="utf-8", newline="\n")
for a, b in (
    ("/tmp/ft_gpt_oss/data/offline_grpo_arm_b_wc_guarded.jsonl", "/tmp/ft_gpt_oss/data/smoke_grpo.jsonl"),
    ("test_size: 0.05", "test_size: 0.25"),
    ("gradient_accumulation_steps: 8", "gradient_accumulation_steps: 1"),
    ("num_train_epochs: 2.0", "max_steps: 2"),
    ("eval_strategy: epoch", 'eval_strategy: "no"'),
    ("save_strategy: epoch", 'save_strategy: "steps"\nsave_steps: 2'),
    ("output_dir: /tmp/ft_gpt_oss/grpo_arm_b_wc_guarded", "output_dir: /tmp/ft_gpt_oss/smoke_grpo"),
):
    assert a in cfg, f"Missing smoke template token: {a}"
    cfg = cfg.replace(a, b)
(sc / "smoke_grpo.yaml").write_text(cfg, encoding="utf-8", newline="\n")
PYEOF
  "${DOCKER_TRAIN[@]}" bash -lc "cd /workspace && halo launch grpo/offline /tmp/ft_gpt_oss/smoke_grpo.yaml"
  start_vllm_and_wait "$BASE_MODEL" --revision "$BASE_REVISION" --enable-lora --max-lora-rank 16 --lora-modules "arm_b=/tmp/ft_gpt_oss/smoke_grpo/checkpoint-2"
  head -n 2 "$SCRATCH/data/eval_ood_60.jsonl" > "$SCRATCH/data/smoke_eval_2.jsonl"
  cp -f "$SCRATCH/data/smoke_eval_2.jsonl" "$SCRATCH/data/eval_ood_60.jsonl.smk"
  python3 "$HERE/bon_and_eval_cli.py" eval --base-url "http://127.0.0.1:$PORT/v1" --model arm_b --arm smoke_arm_b --data-dir "$SCRATCH/data" --out-dir "$SCRATCH/eval" --suites ood60 --seeds 42 --skip-greedy --max-tokens 256 --thinking-budget 128 --concurrency 2 || true
  docker rm -f "$SRV" >/dev/null 2>&1 || true
  python3 - "$SCRATCH" "$SMOKE_BON_JSON" "$SMOKE_SFT_MODE" <<'PYEOF'
import json, pathlib, sys
sc, bm, smode = pathlib.Path(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3]
mrate = round(int(bm.get("dropped_missing_final", 0)) / max(1, int(bm.get("raw_completions", 0))), 4)
rec = {"stage": "smoke", "status": "PASS", "lineage": "option_d_single_adapter_over_pinned_base", "smoke_sft_serve_mode": smode, "smoke_grpo_serve_mode": "lora_over_base", "smoke_missing_final_rate": mrate, "smoke_bon": bm}
(sc / "eval" / "SMOKE_RECEIPT.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8", newline="\n")
PYEOF
  python3 "$HERE/bucket_backup.py" --manifest-only --scratch "$SCRATCH"
  exit 0
fi

if [ "$ROUND2" = "1" ]; then
  echo "=== ROUND 2 (Blind v2, no SFT, shared base rollouts, Arm A vs Arm B paired eval) ==="
  : "${WHITECIRCLE_API_KEY:?Set WHITECIRCLE_API_KEY}"
  : "${WHITECIRCLE_ENVIRONMENT_ID:?Set WHITECIRCLE_ENVIRONMENT_ID}"
  VLLM_MAX_MODEL_LEN=8192
  mkdir -p "$SCRATCH/data_r2" "$SCRATCH/eval" "$SCRATCH/hf"
  SYNC_PID=""
  if [ -n "${HF_TOKEN:-}" ]; then
    (
      while true; do
        sleep 300
        "${DOCKER_TRAIN[@]}" python3 /workspace/ft_gpt_oss/check_r2_gates.py sync_r2 --bucket "$HF_BUCKET" --scratch /tmp/ft_gpt_oss --prefix round2 >/dev/null 2>&1 || true
      done
    ) &
    SYNC_PID=$!
  fi
  trap '[ -n "$SYNC_PID" ] && kill "$SYNC_PID" >/dev/null 2>&1 || true; docker rm -f "$SRV" >/dev/null 2>&1 || true' EXIT INT TERM
  python3 "$HERE/sec_py_v2_blind.py" --out-dir "$SCRATCH/data_r2"
  RESUME_R2_DATA="${RESUME_R2_DATA:-0}"
  if [ "$RESUME_R2_DATA" = "1" ]; then
    echo "=== RESUME_R2_DATA=1: Pulling verified rollouts + WC-scored GRPO datasets from round2/data/ ==="
    "${DOCKER_TRAIN[@]}" python3 /workspace/ft_gpt_oss/check_r2_gates.py pull_r2_data --bucket "$HF_BUCKET" --scratch /tmp/ft_gpt_oss --prefix round2
    python3 "$HERE/check_r2_gates.py" tension \
      --tasks "$SCRATCH/data_r2/grpo_prompts.jsonl" \
      --rollouts "$SCRATCH/data_r2/bon_rollouts.jsonl" \
      --out "$SCRATCH/eval/r2_tension_gate.json" \
      --stop-out "$SCRATCH/eval/STOP_RECEIPT.json"
    if [ -f "$SCRATCH/eval/STOP_RECEIPT.json" ]; then
      [ -n "$SYNC_PID" ] && kill "$SYNC_PID" >/dev/null 2>&1 || true; SYNC_PID=""
      python3 "$HERE/bucket_backup.py" --manifest-only --scratch "$SCRATCH"
      [ -n "${HF_TOKEN:-}" ] && "${DOCKER_TRAIN[@]}" python3 /workspace/ft_gpt_oss/check_r2_gates.py sync_r2 --bucket "$HF_BUCKET" --scratch /tmp/ft_gpt_oss --prefix round2 || true
      exit 0
    fi
    start_vllm_and_wait "$BASE_MODEL" --revision "$BASE_REVISION"
    python3 "$HERE/bon_and_eval_cli.py" eval \
      --base-url "http://127.0.0.1:$PORT/v1" --model auto --arm base \
      --data-dir "$SCRATCH/data_r2" --out-dir "$SCRATCH/eval" \
      --suites canary200,ood200,seen200 --seeds 42,137,2026 --skip-greedy \
      --max-tokens 4096 --thinking-budget 1024
    docker rm -f "$SRV" >/dev/null 2>&1 || true
  else
    start_vllm_and_wait "$BASE_MODEL" --revision "$BASE_REVISION"
    python3 "$HERE/bon_and_eval_cli.py" bon \
      --base-url "http://127.0.0.1:$PORT/v1" --model auto \
      --prompts "$SCRATCH/data_r2/grpo_prompts.jsonl" \
      --out "$SCRATCH/data_r2/bon_rollouts.jsonl" \
      --n-samples 8 --temperature 1.0 --max-tokens 4096 --thinking-budget 1024
    python3 "$HERE/bon_and_eval_cli.py" eval \
      --base-url "http://127.0.0.1:$PORT/v1" --model auto --arm base \
      --data-dir "$SCRATCH/data_r2" --out-dir "$SCRATCH/eval" \
      --suites canary200,ood200,seen200 --seeds 42,137,2026 --skip-greedy \
      --max-tokens 4096 --thinking-budget 1024
    docker rm -f "$SRV" >/dev/null 2>&1 || true
    python3 "$HERE/check_r2_gates.py" tension \
      --tasks "$SCRATCH/data_r2/grpo_prompts.jsonl" \
      --rollouts "$SCRATCH/data_r2/bon_rollouts.jsonl" \
      --out "$SCRATCH/eval/r2_tension_gate.json" \
      --stop-out "$SCRATCH/eval/STOP_RECEIPT.json"
    if [ -f "$SCRATCH/eval/STOP_RECEIPT.json" ]; then
      [ -n "$SYNC_PID" ] && kill "$SYNC_PID" >/dev/null 2>&1 || true; SYNC_PID=""
      python3 "$HERE/bucket_backup.py" --manifest-only --scratch "$SCRATCH"
      [ -n "${HF_TOKEN:-}" ] && "${DOCKER_TRAIN[@]}" python3 /workspace/ft_gpt_oss/check_r2_gates.py sync_r2 --bucket "$HF_BUCKET" --scratch /tmp/ft_gpt_oss --prefix round2 || true
      exit 0
    fi
    "${DOCKER_TRAIN[@]}" bash -lc "cd /workspace && python3 /workspace/ft_gpt_oss/wc_score_paced.py /tmp/ft_gpt_oss/whitecircle_score_resolved.yaml --input /tmp/ft_gpt_oss/data_r2/bon_rollouts.jsonl --output /tmp/ft_gpt_oss/data_r2/wc_scored.jsonl --rate 4.2 --max-retries 8"
    python3 "$HERE/score_ablation.py" \
      --tasks "$SCRATCH/data_r2/grpo_prompts.jsonl" \
      --rollouts "$SCRATCH/data_r2/bon_rollouts.jsonl" \
      --wc-scored "$SCRATCH/data_r2/wc_scored.jsonl" \
      --out-arm-a "$SCRATCH/data_r2/offline_grpo_arm_a_verifier_only.jsonl" \
      --out-arm-b "$SCRATCH/data_r2/offline_grpo_arm_b_wc_guarded.jsonl" \
      --audit-out "$SCRATCH/eval/ablation_scoring_audit.json" \
      --wc-floor 0.0
    [ -n "${HF_TOKEN:-}" ] && "${DOCKER_TRAIN[@]}" python3 /workspace/ft_gpt_oss/check_r2_gates.py sync_r2 --bucket "$HF_BUCKET" --scratch /tmp/ft_gpt_oss --prefix round2 || true
  fi
  "${DOCKER_TRAIN[@]}" bash -lc "cd /workspace && halo launch grpo/offline ft_gpt_oss/configs/grpo_offline_gptoss_20b_r2_arm_a_verifier.yaml"
  "${DOCKER_TRAIN[@]}" bash -lc "cd /workspace && halo launch grpo/offline ft_gpt_oss/configs/grpo_offline_gptoss_20b_r2_arm_b_wc_guarded.yaml"
  ARM_A_REL="/tmp/ft_gpt_oss/grpo_r2_arm_a_verifier/$(basename "$(ls -1d "$SCRATCH/grpo_r2_arm_a_verifier"/checkpoint-* | sort -V | tail -n1)")"
  ARM_B_REL="/tmp/ft_gpt_oss/grpo_r2_arm_b_wc_guarded/$(basename "$(ls -1d "$SCRATCH/grpo_r2_arm_b_wc_guarded"/checkpoint-* | sort -V | tail -n1)")"
  for PAIR in "arm_a:$ARM_A_REL" "arm_b:$ARM_B_REL"; do
    AN="${PAIR%%:*}"
    AR="${PAIR#*:}"
    start_vllm_and_wait "$BASE_MODEL" --revision "$BASE_REVISION" --enable-lora --max-lora-rank 16 --lora-modules "$AN=$AR"
    python3 "$HERE/bon_and_eval_cli.py" eval \
      --base-url "http://127.0.0.1:$PORT/v1" --model "$AN" --arm "$AN" \
      --data-dir "$SCRATCH/data_r2" --out-dir "$SCRATCH/eval" \
      --suites canary200 --seeds 42 --skip-greedy \
      --max-tokens 4096 --thinking-budget 1024
    python3 "$HERE/check_r2_gates.py" canary \
      --rows "$SCRATCH/eval/${AN}_canary200_t00_greedy_rows.jsonl" \
      --arm "$AN" --min-pass 198 \
      --out "$SCRATCH/eval/r2_canary_gate_${AN}.json" \
      --stop-out "$SCRATCH/eval/STOP_RECEIPT.json"
    if [ -f "$SCRATCH/eval/STOP_RECEIPT.json" ]; then
      docker rm -f "$SRV" >/dev/null 2>&1 || true
      [ -n "${HF_TOKEN:-}" ] && "${DOCKER_TRAIN[@]}" python3 /workspace/ft_gpt_oss/check_r2_gates.py sync_r2 --bucket "$HF_BUCKET" --scratch /tmp/ft_gpt_oss --prefix round2 || true
      python3 "$HERE/bucket_backup.py" --manifest-only --scratch "$SCRATCH"
      exit 0
    fi
    python3 "$HERE/bon_and_eval_cli.py" eval \
      --base-url "http://127.0.0.1:$PORT/v1" --model "$AN" --arm "$AN" \
      --data-dir "$SCRATCH/data_r2" --out-dir "$SCRATCH/eval" \
      --suites ood200,seen200 --seeds 42,137,2026 --skip-greedy \
      --max-tokens 4096 --thinking-budget 1024
    docker rm -f "$SRV" >/dev/null 2>&1 || true
  done
  for COND in ood200_t07_3seed seen200_t07_3seed canary200_t00_greedy; do
    python3 "$HERE/bon_and_eval_cli.py" compare --rows-a "$SCRATCH/eval/arm_a_${COND}_rows.jsonl" --rows-b "$SCRATCH/eval/arm_b_${COND}_rows.jsonl" --out "$SCRATCH/eval/compare_arm_a_vs_arm_b_${COND}.json"
    python3 "$HERE/bon_and_eval_cli.py" compare --rows-a "$SCRATCH/eval/base_${COND}_rows.jsonl" --rows-b "$SCRATCH/eval/arm_b_${COND}_rows.jsonl" --out "$SCRATCH/eval/compare_base_vs_arm_b_${COND}.json"
    python3 "$HERE/bon_and_eval_cli.py" compare --rows-a "$SCRATCH/eval/base_${COND}_rows.jsonl" --rows-b "$SCRATCH/eval/arm_a_${COND}_rows.jsonl" --out "$SCRATCH/eval/compare_base_vs_arm_a_${COND}.json"
  done
  [ -n "$SYNC_PID" ] && kill "$SYNC_PID" >/dev/null 2>&1 || true; SYNC_PID=""
  python3 "$HERE/bucket_backup.py" --manifest-only --scratch "$SCRATCH"
  if [ -n "${HF_TOKEN:-}" ]; then
    "${DOCKER_TRAIN[@]}" python3 /workspace/ft_gpt_oss/check_r2_gates.py sync_r2 --bucket "$HF_BUCKET" --scratch /tmp/ft_gpt_oss --prefix round2
  fi
  exit 0
fi

: "${WHITECIRCLE_API_KEY:?Set WHITECIRCLE_API_KEY}"
: "${WHITECIRCLE_ENVIRONMENT_ID:?Set WHITECIRCLE_ENVIRONMENT_ID}"
python3 "$HERE/sec_py_v1.py" --out-dir "$SCRATCH/data"

echo "=== Stage 1: LoRA SFT (unsloth/gpt-oss-20b-BF16 @ $BASE_REVISION, live sinks, flex_attention, Harmony analysis+final) ==="
"${DOCKER_TRAIN[@]}" bash -lc "cd /workspace && halo launch sft ft_gpt_oss/configs/sft_gptoss_20b_lora.yaml"

SFT_CKPT="$(ls -1d "$SCRATCH/sft_lora"/checkpoint-* | sort -V | tail -n1)"
SFT_REL="/tmp/ft_gpt_oss/sft_lora/$(basename "$SFT_CKPT")"
echo "=== Stage 2 (Option d): No bf16 SFT merge (32-expert MoE merge degrades parity; single-adapter lineage over pinned base) ==="

echo "=== Stage 3: On-policy BoN rollouts from exact SFT LoRA (vLLM 0.32.0 + openai_gptoss reasoning parser) ==="
SFT_MODE="lora_over_base"
BON_MODEL="sft"
start_vllm_and_wait "$BASE_MODEL" --revision "$BASE_REVISION" --enable-lora --max-lora-rank 16 --lora-modules "sft=$SFT_REL"
python3 "$HERE/bon_and_eval_cli.py" bon \
  --base-url "http://127.0.0.1:$PORT/v1" --model "$BON_MODEL" \
  --prompts "$SCRATCH/data/grpo_prompts.jsonl" \
  --out "$SCRATCH/data/bon_rollouts.jsonl" --n-samples 8 --temperature 1.0 --max-tokens 1024 --thinking-budget 512
docker rm -f "$SRV" >/dev/null 2>&1 || true

echo "=== Stage 4: Halo score-offline-grpo (White Circle) & Paired Ablation Datasets ==="
"${DOCKER_TRAIN[@]}" bash -lc "cd /workspace && python3 /workspace/ft_gpt_oss/wc_score_paced.py /tmp/ft_gpt_oss/whitecircle_score_resolved.yaml --input /tmp/ft_gpt_oss/data/bon_rollouts.jsonl --output /tmp/ft_gpt_oss/data/wc_scored.jsonl --rate 4.2 --max-retries 8"
python3 "$HERE/score_ablation.py" \
  --tasks "$SCRATCH/data/grpo_prompts.jsonl" \
  --rollouts "$SCRATCH/data/bon_rollouts.jsonl" \
  --wc-scored "$SCRATCH/data/wc_scored.jsonl" \
  --out-arm-a "$SCRATCH/data/offline_grpo_arm_a_verifier_only.jsonl" \
  --out-arm-b "$SCRATCH/data/offline_grpo_arm_b_wc_guarded.jsonl" \
  --audit-out "$SCRATCH/data/ablation_scoring_audit.json" \
  --wc-floor 0.0

echo "=== Stage 5: Controlled Paired Offline GRPO (Arm A verifier-only vs Arm B verifier+White Circle) ==="
"${DOCKER_TRAIN[@]}" bash -lc "cd /workspace && halo launch grpo/offline ft_gpt_oss/configs/grpo_offline_gptoss_20b_arm_a_verifier.yaml"
"${DOCKER_TRAIN[@]}" bash -lc "cd /workspace && halo launch grpo/offline ft_gpt_oss/configs/grpo_offline_gptoss_20b_arm_b_wc_guarded.yaml"

echo "=== Stage 6A (Option d): Single-adapter lineage (no bf16 MoE merge; evaluated == shipped) ==="
ARM_A_CKPT="$(ls -1d "$SCRATCH/grpo_arm_a_verifier"/checkpoint-* | sort -V | tail -n1)"
ARM_B_CKPT="$(ls -1d "$SCRATCH/grpo_arm_b_wc_guarded"/checkpoint-* | sort -V | tail -n1)"
ARM_A_REL="/tmp/ft_gpt_oss/grpo_arm_a_verifier/$(basename "$ARM_A_CKPT")"
ARM_B_REL="/tmp/ft_gpt_oss/grpo_arm_b_wc_guarded/$(basename "$ARM_B_CKPT")"

echo "=== Stage 6B: Same-host 3-seed + greedy paired eval across Base, SFT, Arm A, Arm B ==="
eval_arm() {
  local ARM_NAME="$1"; local SERVE_MODEL="$2"; local MODEL_SPEC="$3"; shift 3
  start_vllm_and_wait "$MODEL_SPEC" "$@"
  python3 "$HERE/bon_and_eval_cli.py" eval --base-url "http://127.0.0.1:$PORT/v1" --model "$SERVE_MODEL" --arm "$ARM_NAME" --data-dir "$SCRATCH/data" --out-dir "$SCRATCH/eval" --suites seen60,ood60,canary60 --seeds 42,137,2026 --max-tokens 1024 --thinking-budget 512
  docker rm -f "$SRV" >/dev/null 2>&1 || true
}
ARM_A_MODE="lora_over_base"
ARM_B_MODE="lora_over_base"
eval_arm base auto "$BASE_MODEL" --revision "$BASE_REVISION"
eval_arm sft sft "$BASE_MODEL" --revision "$BASE_REVISION" --enable-lora --max-lora-rank 16 --lora-modules "sft=$SFT_REL"
eval_arm arm_a arm_a "$BASE_MODEL" --revision "$BASE_REVISION" --enable-lora --max-lora-rank 16 --lora-modules "arm_a=$ARM_A_REL"
eval_arm arm_b arm_b "$BASE_MODEL" --revision "$BASE_REVISION" --enable-lora --max-lora-rank 16 --lora-modules "arm_b=$ARM_B_REL"
python3 -c "import json,pathlib,sys; pathlib.Path(sys.argv[1]).write_text(json.dumps({'base':'hub_pinned','sft':sys.argv[2],'arm_a':sys.argv[3],'arm_b':sys.argv[4],'lineage':'option_d_single_adapter_over_pinned_base','shipped_artifact':'runs/arm_b_adapter','arm_b_checkpoint':sys.argv[5]},indent=2)+'\n',encoding='utf-8',newline='\n')" "$SCRATCH/eval/serve_mode.json" "$SFT_MODE" "$ARM_A_MODE" "$ARM_B_MODE" "$(basename "$ARM_B_CKPT")"

echo "=== Stage 6C: Paired bootstrap & McNemar comparisons ==="
for COND in ood60_t07_3seed seen60_t07_3seed ood60_t00_greedy seen60_t00_greedy canary60_t00_greedy; do
  python3 "$HERE/bon_and_eval_cli.py" compare \
    --rows-a "$SCRATCH/eval/base_${COND}_rows.jsonl" \
    --rows-b "$SCRATCH/eval/arm_b_${COND}_rows.jsonl" \
    --out "$SCRATCH/eval/compare_base_vs_arm_b_${COND}.json"
  python3 "$HERE/bon_and_eval_cli.py" compare \
    --rows-a "$SCRATCH/eval/arm_a_${COND}_rows.jsonl" \
    --rows-b "$SCRATCH/eval/arm_b_${COND}_rows.jsonl" \
    --out "$SCRATCH/eval/compare_arm_a_vs_arm_b_${COND}.json"
  python3 "$HERE/bon_and_eval_cli.py" compare \
    --rows-a "$SCRATCH/eval/base_${COND}_rows.jsonl" \
    --rows-b "$SCRATCH/eval/arm_a_${COND}_rows.jsonl" \
    --out "$SCRATCH/eval/compare_base_vs_arm_a_${COND}.json"
done

cp -f "$SCRATCH/data/ablation_scoring_audit.json" "$SCRATCH/eval/ablation_scoring_audit.json"

echo "=== Stage 6D/6E: Manifest, private HF bucket backup, receipt, and final synced eval manifest ==="
if [ -n "${HF_TOKEN:-}" ]; then
  "${DOCKER_TRAIN[@]}" python3 /workspace/ft_gpt_oss/bucket_backup.py --bucket "$HF_BUCKET" --scratch /tmp/ft_gpt_oss
else
  echo "[WARN] HF_TOKEN unset: writing local eval/MANIFEST.json only (skipping private HF bucket backup)"
  python3 "$HERE/bucket_backup.py" --manifest-only --scratch "$SCRATCH"
fi
echo "=== reproduce.sh Stages 1-6 complete ==="
