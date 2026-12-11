#!/usr/bin/env bash
# Token-free, container-native paired judge eval for ft-gpt-oss (runs inside public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0)
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LANE="$REPO_ROOT/ft_gpt_oss"
TEMPLATE="$REPO_ROOT/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
PARSER="/opt/gpt_oss_reasoning_parser.py"
BASE_MODEL="unsloth/gpt-oss-20b-BF16"
BASE_REV="5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
ADAPTER_REPO="${FT_GPT_OSS_ADAPTER:-RoosterCogburn77/nodehome-gpt-oss-20b-wc-guarded-r4}"
OUT_DIR="${FT_GPT_OSS_OUT:-/tmp/ft_gpt_oss_judge}"
PORT="${PORT:-8000}"
CONC="${EVAL_CONCURRENCY:-16}"
PREFLIGHT=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --preflight) PREFLIGHT=1; shift ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --adapter) ADAPTER_REPO="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done
case "$OUT_DIR" in /tmp/*) ;; *) echo "REFUSED: --out-dir must sit inside /tmp" >&2; exit 2 ;; esac
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN HF_API_TOKEN WHITECIRCLE_API_KEY WHITECIRCLE_ENVIRONMENT_ID || true
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HOME="$OUT_DIR/hf_home"
mkdir -p "$OUT_DIR/data_r2" "$OUT_DIR/eval"
[ -f "$TEMPLATE" ] || { echo "Missing chat template $TEMPLATE" >&2; exit 3; }
[ -f "$PARSER" ] || { echo "Missing reasoning parser $PARSER" >&2; exit 3; }
python3 "$LANE/sec_py_v2_blind.py" --out-dir "$OUT_DIR/data_r2"
if [ "$PREFLIGHT" -eq 1 ]; then
  python3 - "$LANE" "$OUT_DIR/data_r2" <<'PYEOF'
import pathlib, shutil, sys
sys.path.insert(0, sys.argv[1])
import sec_py_v1, sec_py_v2_blind, bon_and_eval_cli
assert shutil.which("vllm"), "vllm missing"
for fn in ("eval_ood_200.jsonl", "eval_seen_200.jsonl", "eval_canary_200.jsonl"):
    assert (pathlib.Path(sys.argv[2]) / fn).is_file(), f"missing {fn}"
print("JUDGE_PREFLIGHT_OK", flush=True)
PYEOF
  exit 0
fi
LOCAL_ADAPTER="$ADAPTER_REPO"
if [ ! -d "$LOCAL_ADAPTER" ]; then
  LOCAL_ADAPTER="$OUT_DIR/adapter"
  python3 - "$ADAPTER_REPO" "$LOCAL_ADAPTER" <<'PYEOF'
import pathlib, sys
from huggingface_hub import snapshot_download
repo, dst = sys.argv[1], pathlib.Path(sys.argv[2])
snapshot_download(repo, repo_type="model", local_dir=str(dst), token=False)
assert (dst / "adapter_config.json").is_file(), f"adapter_config.json missing in {dst}"
assert (dst / "adapter_model.safetensors").is_file(), f"adapter_model.safetensors missing in {dst}"
print("ADAPTER_DOWNLOAD_OK", dst, flush=True)
PYEOF
fi
[ -f "$LOCAL_ADAPTER/adapter_config.json" ] && [ -f "$LOCAL_ADAPTER/adapter_model.safetensors" ] || { echo "FATAL: invalid adapter dir $LOCAL_ADAPTER" >&2; exit 20; }
VLLM_PID=""
cleanup() { [ -n "$VLLM_PID" ] && kill "$VLLM_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
vllm serve "$BASE_MODEL" --revision "$BASE_REV" --enable-lora --max-lora-rank 16 --max-loras 1 \
  --lora-modules "arm_b_r4=$LOCAL_ADAPTER" --port "$PORT" --dtype bfloat16 --max-model-len 8192 \
  --chat-template "$TEMPLATE" --reasoning-parser-plugin "$PARSER" --reasoning-parser openai_gptoss > "$OUT_DIR/vllm.log" 2>&1 &
VLLM_PID=$!
READY=0
for _ in $(seq 1 180); do
  if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/v1/models', timeout=5)" >/dev/null 2>&1; then READY=1; break; fi
  kill -0 "$VLLM_PID" 2>/dev/null || { tail -n 100 "$OUT_DIR/vllm.log" >&2 || true; exit 21; }
  sleep 5
done
[ "$READY" -eq 1 ] || { echo "FATAL: vLLM timeout" >&2; exit 21; }
python3 "$LANE/bon_and_eval_cli.py" eval --base-url "http://127.0.0.1:$PORT/v1" --model "$BASE_MODEL" --arm base --data-dir "$OUT_DIR/data_r2" --out-dir "$OUT_DIR/eval" --suites canary200,ood200,seen200 --seeds 42,137,2026 --skip-greedy --max-tokens 4096 --thinking-budget 1024 --concurrency "$CONC"
python3 "$LANE/bon_and_eval_cli.py" eval --base-url "http://127.0.0.1:$PORT/v1" --model arm_b_r4 --arm arm_b_r4 --data-dir "$OUT_DIR/data_r2" --out-dir "$OUT_DIR/eval" --suites canary200,ood200,seen200 --seeds 42,137,2026 --skip-greedy --max-tokens 4096 --thinking-budget 1024 --concurrency "$CONC"
for C in ood200_t07_3seed seen200_t07_3seed canary200_t00_greedy; do
  python3 "$LANE/bon_and_eval_cli.py" compare --rows-a "$OUT_DIR/eval/base_${C}_rows.jsonl" --rows-b "$OUT_DIR/eval/arm_b_r4_${C}_rows.jsonl" --out "$OUT_DIR/eval/compare_base_vs_arm_b_r4_${C}.json"
done
echo "JUDGE_EVAL_COMPLETE out=$OUT_DIR/eval"
