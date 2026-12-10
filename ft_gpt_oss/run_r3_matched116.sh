#!/usr/bin/env bash
# ft_gpt_oss/run_r3_matched116.sh: Single warm 1x H100 matched-116 Arm B + same-server 3-arm eval (syncs ONLY to round3/)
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
VLLM_MAX_MODEL_LEN=8192

mkdir -p "$SCRATCH/data_r2" "$SCRATCH/eval" "$SCRATCH/hf"
DOCKER_TRAIN=(docker run --rm --gpus all --network=host --ipc=host
  -e HF_HOME=/tmp/ft_gpt_oss/hf -e HF_TOKEN="${HF_TOKEN:-}" -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -v "$REPO_ROOT":/workspace:ro -v "$SCRATCH":/tmp/ft_gpt_oss "$TRAIN_IMAGE")
DOCKER_CPU=(docker run --rm --network=host
  -e HF_HOME=/tmp/ft_gpt_oss/hf -e HF_TOKEN="${HF_TOKEN:-}"
  -v "$REPO_ROOT":/workspace:ro -v "$SCRATCH":/tmp/ft_gpt_oss "$TRAIN_IMAGE")
SRV="ft-gpt-oss-vllm-r3-$$"
SYNC_PID=""
cleanup() { [ -n "$SYNC_PID" ] && kill "$SYNC_PID" >/dev/null 2>&1 || true; docker rm -f "$SRV" >/dev/null 2>&1 || true; }
trap cleanup EXIT INT TERM

echo "=== ROUND 3: Matched-116 Arm B + Same-Server 3-Arm Eval (prefix=round3) ==="
python3 "$HERE/sec_py_v2_blind.py" --out-dir "$SCRATCH/data_r2"
"${DOCKER_CPU[@]}" python3 /workspace/ft_gpt_oss/check_r2_gates.py pull_r3_inputs --bucket "$HF_BUCKET" --scratch /tmp/ft_gpt_oss

if [ -n "${HF_TOKEN:-}" ]; then
  (while true; do sleep 300; "${DOCKER_CPU[@]}" python3 /workspace/ft_gpt_oss/check_r2_gates.py sync_r3 --bucket "$HF_BUCKET" --scratch /tmp/ft_gpt_oss --prefix round3 >/dev/null 2>&1 || true; done) &
  SYNC_PID=$!
fi

echo "=== R3 Step 1: Train Arm B max_steps=116 in hopper-1.3.0 ==="
"${DOCKER_TRAIN[@]}" bash -lc "cd /workspace && halo launch grpo/offline ft_gpt_oss/configs/grpo_offline_gptoss_20b_r3_arm_b_matched116.yaml"
ARM_B_CKPT="$SCRATCH/grpo_r3_arm_b_matched116/checkpoint-116"
[ -f "$ARM_B_CKPT/adapter_config.json" ] && [ -f "$ARM_B_CKPT/adapter_model.safetensors" ] && [ -f "$ARM_B_CKPT/trainer_state.json" ] || { echo "FATAL: missing $ARM_B_CKPT artifacts" >&2; exit 22; }
python3 - "$ARM_B_CKPT/trainer_state.json" "$SCRATCH/eval/r3_train_kl_summary.json" <<'PYEOF'
import json, pathlib, sys
ts = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
gs = int(ts.get("global_step", -1))
assert gs == 116, f"Expected global_step==116, got {gs}"
hist = [h for h in ts.get("log_history", []) if "loss" in h]
pos = [float(h["positive/kl_mean"]) for h in hist if "positive/kl_mean" in h]
neg = [float(h["negative/kl_mean"]) for h in hist if "negative/kl_mean" in h]
out = {"global_step": gs, "logged_steps": len(hist), "pos_kl_mean": round(sum(pos)/max(1,len(pos)), 6), "pos_kl_max": round(max(pos, default=0.0), 6), "neg_kl_mean": round(sum(neg)/max(1,len(neg)), 6), "neg_kl_max": round(max(neg, default=0.0), 6)}
pathlib.Path(sys.argv[2]).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
print("R3_TRAIN_STATE_OK", json.dumps(out))
PYEOF
[ -n "${HF_TOKEN:-}" ] && "${DOCKER_CPU[@]}" python3 /workspace/ft_gpt_oss/check_r2_gates.py sync_r3 --bucket "$HF_BUCKET" --scratch /tmp/ft_gpt_oss --prefix round3 || true

echo "=== R3 Step 2: Launch ONE warm vLLM --enable-lora server for Base + arm_a + arm_b_r3 ==="
docker rm -f "$SRV" >/dev/null 2>&1 || true
docker run -d --name "$SRV" --gpus all --network=host --ipc=host \
  -e HF_HOME=/tmp/ft_gpt_oss/hf -e HF_TOKEN="${HF_TOKEN:-}" \
  -v "$REPO_ROOT":/workspace:ro -v "$SCRATCH":/tmp/ft_gpt_oss \
  "$VLLM_IMAGE" "$BASE_MODEL" --revision "$BASE_REVISION" \
  --enable-lora --max-lora-rank 16 --max-loras 2 \
  --lora-modules "arm_a=/tmp/ft_gpt_oss/arm_a_ckpt116" "arm_b_r3=/tmp/ft_gpt_oss/grpo_r3_arm_b_matched116/checkpoint-116" \
  --port "$PORT" --dtype bfloat16 --max-model-len "$VLLM_MAX_MODEL_LEN" \
  --chat-template /workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss

READY=0
for _ in $(seq 1 "$VLLM_WAIT_ITERS"); do
  if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then READY=1; break; fi
  docker ps -q --filter "name=^/${SRV}$" | grep -q . || { docker logs --tail 200 "$SRV" >&2 || true; exit 21; }
  sleep 5
done
[ "$READY" -eq 1 ] || { echo "FATAL: vLLM timeout" >&2; docker logs --tail 200 "$SRV" >&2 || true; exit 21; }
python3 -c 'import json,sys,urllib.request; ids={m["id"] for m in json.loads(urllib.request.urlopen(sys.argv[1],timeout=20).read())["data"]}; miss={sys.argv[2],"arm_a","arm_b_r3"}-ids; assert not miss, f"Missing vLLM models {miss} in {ids}"; print("VLLM_MODELS_OK", sorted(ids))' "http://127.0.0.1:$PORT/v1/models" "$BASE_MODEL"

echo "=== R3 Step 3: Canary-first gate on arm_b_r3 (>= 198/200) ==="
python3 "$HERE/bon_and_eval_cli.py" eval --base-url "http://127.0.0.1:$PORT/v1" --model arm_b_r3 --arm arm_b_r3 --data-dir "$SCRATCH/data_r2" --out-dir "$SCRATCH/eval" --suites canary200 --seeds 42 --skip-greedy --max-tokens 4096 --thinking-budget 1024
python3 "$HERE/check_r2_gates.py" canary --rows "$SCRATCH/eval/arm_b_r3_canary200_t00_greedy_rows.jsonl" --arm arm_b_r3 --min-pass 198 --out "$SCRATCH/eval/r3_canary_gate_arm_b_r3.json" --stop-out "$SCRATCH/eval/STOP_RECEIPT.json"
if [ -f "$SCRATCH/eval/STOP_RECEIPT.json" ]; then
  docker rm -f "$SRV" >/dev/null 2>&1 || true; [ -n "$SYNC_PID" ] && kill "$SYNC_PID" >/dev/null 2>&1 || true; SYNC_PID=""
  python3 "$HERE/bucket_backup.py" --manifest-only --scratch "$SCRATCH"
  [ -n "${HF_TOKEN:-}" ] && "${DOCKER_CPU[@]}" python3 /workspace/ft_gpt_oss/check_r2_gates.py sync_r3 --bucket "$HF_BUCKET" --scratch /tmp/ft_gpt_oss --prefix round3 || true
  exit 0
fi

echo "=== R3 Step 4: Same-server 3-seed paired eval (arm_b_r3, arm_a, base) ==="
python3 "$HERE/bon_and_eval_cli.py" eval --base-url "http://127.0.0.1:$PORT/v1" --model arm_b_r3 --arm arm_b_r3 --data-dir "$SCRATCH/data_r2" --out-dir "$SCRATCH/eval" --suites ood200,seen200 --seeds 42,137,2026 --skip-greedy --max-tokens 4096 --thinking-budget 1024
python3 "$HERE/bon_and_eval_cli.py" eval --base-url "http://127.0.0.1:$PORT/v1" --model arm_a --arm arm_a --data-dir "$SCRATCH/data_r2" --out-dir "$SCRATCH/eval" --suites canary200,ood200,seen200 --seeds 42,137,2026 --skip-greedy --max-tokens 4096 --thinking-budget 1024
python3 "$HERE/bon_and_eval_cli.py" eval --base-url "http://127.0.0.1:$PORT/v1" --model "$BASE_MODEL" --arm base --data-dir "$SCRATCH/data_r2" --out-dir "$SCRATCH/eval" --suites canary200,ood200,seen200 --seeds 42,137,2026 --skip-greedy --max-tokens 4096 --thinking-budget 1024
docker rm -f "$SRV" >/dev/null 2>&1 || true

for COND in ood200_t07_3seed seen200_t07_3seed canary200_t00_greedy; do
  python3 "$HERE/bon_and_eval_cli.py" compare --rows-a "$SCRATCH/eval/arm_a_${COND}_rows.jsonl" --rows-b "$SCRATCH/eval/arm_b_r3_${COND}_rows.jsonl" --out "$SCRATCH/eval/compare_arm_a_vs_arm_b_r3_${COND}.json"
  python3 "$HERE/bon_and_eval_cli.py" compare --rows-a "$SCRATCH/eval/base_${COND}_rows.jsonl" --rows-b "$SCRATCH/eval/arm_b_r3_${COND}_rows.jsonl" --out "$SCRATCH/eval/compare_base_vs_arm_b_r3_${COND}.json"
  python3 "$HERE/bon_and_eval_cli.py" compare --rows-a "$SCRATCH/eval/base_${COND}_rows.jsonl" --rows-b "$SCRATCH/eval/arm_a_${COND}_rows.jsonl" --out "$SCRATCH/eval/compare_base_vs_arm_a_${COND}.json"
done
[ -n "$SYNC_PID" ] && kill "$SYNC_PID" >/dev/null 2>&1 || true; SYNC_PID=""
python3 "$HERE/bucket_backup.py" --manifest-only --scratch "$SCRATCH"
[ -n "${HF_TOKEN:-}" ] && "${DOCKER_CPU[@]}" python3 /workspace/ft_gpt_oss/check_r2_gates.py sync_r3 --bucket "$HF_BUCKET" --scratch /tmp/ft_gpt_oss --prefix round3
echo "=== ROUND 3 COMPLETE ==="
