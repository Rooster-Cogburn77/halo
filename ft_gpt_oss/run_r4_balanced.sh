#!/usr/bin/env bash
# Track 12 ft-gpt-oss Round 4: family-balanced White Circle offline GRPO (238 steps, kl_beta=0.025) + 3-arm eval (prefix=round4)
set -euo pipefail
SCRATCH="${SCRATCH:-/tmp/ft_gpt_oss}"
CODE="${CODE:-/tmp/ft_gpt_oss/r4_code}"
TRAIN_IMAGE="${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
VLLM_IMAGE="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}"
BASE_MODEL="${BASE_MODEL:-unsloth/gpt-oss-20b-BF16}"
BASE_REV="${BASE_REV:-5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e}"
HF_BUCKET="${HF_BUCKET:-RoosterCogburn77/halo-ft-gpt-oss}"
PREFIX="${PREFIX:-round4}"
PORT="${PORT:-8000}"
CONC="${EVAL_CONCURRENCY:-16}"
EXPECTED_SHA="5c1835454747fdc17508fd0fadd402ad78603ef50566fc3f4b1ac835eda83961"

[ -f "$SCRATCH/.remote.env" ] && { chmod 600 "$SCRATCH/.remote.env"; set -a; source "$SCRATCH/.remote.env"; set +a; }
mkdir -p "$SCRATCH/data_r2" "$SCRATCH/data_r4" "$SCRATCH/eval" "$SCRATCH/hf" "$SCRATCH/arm_a_ckpt116"
SRV="ft-gpt-oss-vllm-r4-$$"

sync_round4() {
  [ -n "${HF_TOKEN:-}" ] || return 0
  local SYNC_IMG=""
  if docker image inspect "$TRAIN_IMAGE" >/dev/null 2>&1; then SYNC_IMG="$TRAIN_IMAGE"
  elif docker image inspect "$VLLM_IMAGE" >/dev/null 2>&1; then SYNC_IMG="$VLLM_IMAGE"
  else echo "SKIP_SYNC: no halo image cached locally"; return 0; fi
  docker run -i --rm --network=host -e BKT_TOKEN="$HF_TOKEN" -e HF_BUCKET="$HF_BUCKET" -e PREFIX="$PREFIX"     -v "$SCRATCH":/tmp/ft_gpt_oss "$SYNC_IMG"     env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE -u HF_DATASETS_OFFLINE python3 - <<'PYEOF'
import hashlib, json, os, pathlib
from huggingface_hub import HfApi
api = HfApi(token=os.environ["BKT_TOKEN"])
bkt, pf = os.environ["HF_BUCKET"], os.environ["PREFIX"].strip("/")
api.create_bucket(bkt, private=True, exist_ok=True)
sc = pathlib.Path("/tmp/ft_gpt_oss")
ev = sc / "eval"
if ev.is_dir():
    man = {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(ev.iterdir()) if p.is_file() and p.name != "MANIFEST.json"}
    if man: (ev / "MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n", "utf-8", newline="\n")
lg = sc / "r4.log"
if lg.is_file() and lg.stat().st_size > 0:
    ld = sc / "logs"; ld.mkdir(exist_ok=True); (ld / "r4.log").write_bytes(lg.read_bytes())
for rel, sub in (("logs", "logs"), ("eval", "eval"), ("grpo_r4_arm_b_balanced", "runs/arm_b_r4_adapter")):
    d = sc / rel
    if not d.is_dir(): continue
    lmap = {p.relative_to(d).as_posix(): p.stat().st_size for p in sorted(d.rglob("*")) if p.is_file()}
    if not lmap: continue
    dst = f"{pf}/{sub}"
    api.sync_bucket(str(d), f"hf://buckets/{bkt}/{dst}", quiet=True)
    rmap = {str(it.path).lstrip("/")[len(dst)+1:]: int(it.size) for it in api.list_bucket_tree(bkt, prefix=dst, recursive=True) if getattr(it, "type", "") == "file" and str(it.path).lstrip("/").startswith(dst + "/")}
    bad = [k for k, v in lmap.items() if rmap.get(k) != v]
    assert not bad, f"Size mismatch under {dst}: {bad[:5]}"
    print(f"R4_SYNC_VERIFIED dst={dst} files={len(lmap)} bytes={sum(lmap.values())}", flush=True)
PYEOF
}

cleanup() {
  docker rm -f "$SRV" >/dev/null 2>&1 || true
  sync_round4 || true
  rm -f "$SCRATCH/.remote.env"
}
trap cleanup EXIT INT TERM

# Minute-1 host & bundle check
command -v nvidia-smi >/dev/null && command -v docker >/dev/null || { echo "FATAL: nvidia-smi/docker missing" >&2; exit 11; }
DRV="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | tr -d '[:space:]')"
[ "${DRV%%.*}" -ge 580 ] || { echo "FATAL: driver $DRV < R580" >&2; exit 13; }
[ "$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)" -eq 1 ] || { echo "FATAL: expected 1 GPU" >&2; exit 17; }
df -h / /tmp /home /ephemeral /mnt /data 2>/dev/null || df -h
BEST_DIR="/tmp/ft_gpt_oss/hf"; BEST_GB="$(df -BG /tmp | awk 'NR==2{gsub("G","",$4);print $4}')"
for CAND in /ephemeral /mnt /data /home/ubuntu /home; do
  if [ -d "$CAND" ] && [ -w "$CAND" ]; then
    GB="$(df -BG "$CAND" | awk 'NR==2{gsub("G","",$4);print $4}')"
    if [ "${GB:-0}" -gt "${BEST_GB:-0}" ]; then BEST_GB="$GB"; BEST_DIR="$CAND/ft_gpt_oss_hf"; fi
  fi
done
echo "R4_DISK_CHECK best_dir=$BEST_DIR free_gb=$BEST_GB tmp_gb=$(df -BG /tmp | awk 'NR==2{gsub(\"G\",\"\",$4);print $4}')"
[ "${BEST_GB:-0}" -ge 80 ] || { echo "FATAL: max free disk ${BEST_GB}G < 80G" >&2; exit 14; }
if [ "$BEST_DIR" != "/tmp/ft_gpt_oss/hf" ]; then mkdir -p "$BEST_DIR"; rmdir "$SCRATCH/hf" 2>/dev/null || true; ln -sfn "$BEST_DIR" "$SCRATCH/hf"; fi
HF_HOST_DIR="$(readlink -f "$SCRATCH/hf")"
for f in configs/grpo_offline_gptoss_20b_r4_arm_b_balanced.yaml data_r4/offline_grpo_arm_b_r4_balanced.jsonl sec_py_v1.py sec_py_v2_blind.py bon_and_eval_cli.py check_r2_gates.py gpt-oss-harmony.jinja; do
  [ -f "$CODE/$f" ] || { echo "FATAL: missing $CODE/$f" >&2; exit 15; }
done
cp "$CODE/data_r4/offline_grpo_arm_b_r4_balanced.jsonl" "$SCRATCH/data_r4/offline_grpo_arm_b_r4_balanced.jsonl"
ACTUAL_SHA="$(sha256sum "$SCRATCH/data_r4/offline_grpo_arm_b_r4_balanced.jsonl" | awk '{print $1}')"
[ "$ACTUAL_SHA" = "$EXPECTED_SHA" ] || { echo "FATAL: R4 dataset sha256 mismatch $ACTUAL_SHA != $EXPECTED_SHA" >&2; exit 16; }
echo "R4_MINUTE1_OK driver=$DRV data_sha=${ACTUAL_SHA:0:16}"

# Generate blind eval suites + pull Arm A ckpt-116 + snapshot base model
python3 "$CODE/sec_py_v2_blind.py" --out-dir "$SCRATCH/data_r2"
docker run -i --rm --network=host -e BKT_TOKEN="${HF_TOKEN:?Missing HF_TOKEN}" -e HF_BUCKET="$HF_BUCKET" -e HF_HOME=/tmp/ft_gpt_oss/hf   -e BASE_MODEL="$BASE_MODEL" -e BASE_REV="$BASE_REV" -v "$SCRATCH":/tmp/ft_gpt_oss -v "$HF_HOST_DIR":/tmp/ft_gpt_oss/hf "$TRAIN_IMAGE"   env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE -u HF_DATASETS_OFFLINE python3 - <<'PYEOF'
import os, pathlib
from huggingface_hub import HfApi, snapshot_download
api = HfApi(token=os.environ["BKT_TOKEN"])
adir = pathlib.Path("/tmp/ft_gpt_oss/arm_a_ckpt116"); adir.mkdir(parents=True, exist_ok=True)
api.sync_bucket(f"hf://buckets/{os.environ['HF_BUCKET']}/round2/runs/arm_a_adapter/checkpoint-116", str(adir), quiet=True)
ac, am = adir / "adapter_config.json", adir / "adapter_model.safetensors"
assert ac.is_file() and ac.stat().st_size == 1193 and am.is_file() and am.stat().st_size == 15951000, "Arm A ckpt116 size mismatch"
snapshot_download(os.environ["BASE_MODEL"], revision=os.environ["BASE_REV"], token=os.environ["BKT_TOKEN"])
print("R4_INPUTS_OK arm_a_bytes=", ac.stat().st_size + am.stat().st_size, flush=True)
PYEOF

# Step 1: Unmounted hopper-1.3.0 offline GRPO (238 steps, kl_beta=0.025)
docker run --rm --gpus all --network=host --ipc=host   -e HF_HOME=/tmp/ft_gpt_oss/hf -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_DATASETS_OFFLINE=1   -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   -v "$CODE":/code:ro -v "$SCRATCH":/tmp/ft_gpt_oss -v "$HF_HOST_DIR":/tmp/ft_gpt_oss/hf "$TRAIN_IMAGE"   bash -lc "cd /workspace && halo launch grpo/offline /code/configs/grpo_offline_gptoss_20b_r4_arm_b_balanced.yaml"

CKPT="$SCRATCH/grpo_r4_arm_b_balanced/checkpoint-238"
[ -f "$CKPT/adapter_config.json" ] && [ -f "$CKPT/adapter_model.safetensors" ] && [ -f "$CKPT/trainer_state.json" ] || { echo "FATAL: missing checkpoint-238" >&2; exit 22; }
python3 - "$CKPT/trainer_state.json" "$SCRATCH/eval/r4_train_kl_summary.json" <<'PYEOF'
import json, pathlib, sys
ts = json.loads(pathlib.Path(sys.argv[1]).read_text("utf-8"))
assert int(ts.get("global_step", -1)) == 238, ts.get("global_step")
hist = [h for h in ts.get("log_history", []) if "loss" in h]
pos = [float(h["positive/kl_mean"]) for h in hist if "positive/kl_mean" in h]
neg = [float(h["negative/kl_mean"]) for h in hist if "negative/kl_mean" in h]
out = {"global_step": 238, "logged_steps": len(hist), "pos_kl_mean": round(sum(pos)/max(1,len(pos)),6), "pos_kl_max": round(max(pos,default=0.0),6), "neg_kl_mean": round(sum(neg)/max(1,len(neg)),6), "neg_kl_max": round(max(neg,default=0.0),6)}
pathlib.Path(sys.argv[2]).write_text(json.dumps(out, indent=2) + "\n", "utf-8", newline="\n")
print("R4_TRAIN_STATE_OK", json.dumps(out))
PYEOF
sync_round4
docker rmi -f "$TRAIN_IMAGE" >/dev/null 2>&1 || true

# Step 2: ONE warm vLLM --enable-lora server serving Base + arm_a + arm_b_r4
docker run -d --name "$SRV" --gpus all --network=host --ipc=host   -e HF_HOME=/tmp/ft_gpt_oss/hf -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1   -v "$CODE":/code:ro -v "$SCRATCH":/tmp/ft_gpt_oss -v "$HF_HOST_DIR":/tmp/ft_gpt_oss/hf "$VLLM_IMAGE"   "$BASE_MODEL" --revision "$BASE_REV" --enable-lora --max-lora-rank 16 --max-loras 2   --lora-modules "arm_a=/tmp/ft_gpt_oss/arm_a_ckpt116" "arm_b_r4=/tmp/ft_gpt_oss/grpo_r4_arm_b_balanced/checkpoint-238"   --port "$PORT" --dtype bfloat16 --max-model-len 8192   --chat-template /code/gpt-oss-harmony.jinja --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss
READY=0
for _ in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then READY=1; break; fi
  docker ps -q --filter "name=^/${SRV}$" | grep -q . || { docker logs --tail 100 "$SRV" >&2 || true; exit 21; }
  sleep 5
done
[ "$READY" -eq 1 ] || { echo "FATAL: vLLM timeout" >&2; exit 21; }

# Step 3: Canary-first gate (>= 199/200)
python3 "$CODE/bon_and_eval_cli.py" eval --base-url "http://127.0.0.1:$PORT/v1" --model arm_b_r4 --arm arm_b_r4 --data-dir "$SCRATCH/data_r2" --out-dir "$SCRATCH/eval" --suites canary200 --seeds 42 --skip-greedy --max-tokens 4096 --thinking-budget 1024 --concurrency "$CONC"
python3 "$CODE/check_r2_gates.py" canary --rows "$SCRATCH/eval/arm_b_r4_canary200_t00_greedy_rows.jsonl" --arm arm_b_r4 --min-pass 199 --out "$SCRATCH/eval/r4_canary_gate_arm_b_r4.json" --stop-out "$SCRATCH/eval/STOP_RECEIPT.json"
if [ -f "$SCRATCH/eval/STOP_RECEIPT.json" ]; then
  echo "R4_STOPPED_CANARY_GATE"; exit 0
fi

# Step 4: Same-server 3-arm 3-seed paired eval + comparisons
python3 "$CODE/bon_and_eval_cli.py" eval --base-url "http://127.0.0.1:$PORT/v1" --model arm_b_r4 --arm arm_b_r4 --data-dir "$SCRATCH/data_r2" --out-dir "$SCRATCH/eval" --suites ood200,seen200 --seeds 42,137,2026 --skip-greedy --max-tokens 4096 --thinking-budget 1024 --concurrency "$CONC"
python3 "$CODE/bon_and_eval_cli.py" eval --base-url "http://127.0.0.1:$PORT/v1" --model arm_a --arm arm_a --data-dir "$SCRATCH/data_r2" --out-dir "$SCRATCH/eval" --suites canary200,ood200,seen200 --seeds 42,137,2026 --skip-greedy --max-tokens 4096 --thinking-budget 1024 --concurrency "$CONC"
python3 "$CODE/bon_and_eval_cli.py" eval --base-url "http://127.0.0.1:$PORT/v1" --model "$BASE_MODEL" --arm base --data-dir "$SCRATCH/data_r2" --out-dir "$SCRATCH/eval" --suites canary200,ood200,seen200 --seeds 42,137,2026 --skip-greedy --max-tokens 4096 --thinking-budget 1024 --concurrency "$CONC"
docker rm -f "$SRV" >/dev/null 2>&1 || true
for COND in ood200_t07_3seed seen200_t07_3seed canary200_t00_greedy; do
  python3 "$CODE/bon_and_eval_cli.py" compare --rows-a "$SCRATCH/eval/arm_a_${COND}_rows.jsonl" --rows-b "$SCRATCH/eval/arm_b_r4_${COND}_rows.jsonl" --out "$SCRATCH/eval/compare_arm_a_vs_arm_b_r4_${COND}.json"
  python3 "$CODE/bon_and_eval_cli.py" compare --rows-a "$SCRATCH/eval/base_${COND}_rows.jsonl" --rows-b "$SCRATCH/eval/arm_b_r4_${COND}_rows.jsonl" --out "$SCRATCH/eval/compare_base_vs_arm_b_r4_${COND}.json"
  python3 "$CODE/bon_and_eval_cli.py" compare --rows-a "$SCRATCH/eval/base_${COND}_rows.jsonl" --rows-b "$SCRATCH/eval/arm_a_${COND}_rows.jsonl" --out "$SCRATCH/eval/compare_base_vs_arm_a_${COND}.json"
done
echo "R4_BREV_JOB_COMPLETE"
