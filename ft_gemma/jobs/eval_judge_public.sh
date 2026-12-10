#!/usr/bin/env bash
# ft_gemma/jobs/eval_judge_public.sh: the paired eval judge for calendar_exact_v1 (Track 14, ft-gemma).
#
# One command, run INSIDE public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 from the repo root, on one node: no
# docker inside, no token, and every output under /tmp/ft_gemma_judge. It serves the pinned base model with the
# trained adapter as a LoRA module (vllm serve --enable-lora), then scores base and adapter on the
# calendar_exact_v1 splits with ft_gemma/eval_calendar_v1.py and pairs them.
#
#   bash ft_gemma/jobs/eval_judge_public.sh --preflight
#       Verifies, offline (no GPU, no network, nothing written): the lane's imports, the generated data against
#       its manifest, and the verifier's self-checks, inside this image. Prints JUDGE_PREFLIGHT_OK and exits 0.
#
#   bash ft_gemma/jobs/eval_judge_public.sh --adapter <path-or-repo-id> [--out-dir DIR] [--port PORT]
#       The judge: serves base + adapter and runs the paired eval. Needs a GPU, the network for the model and
#       adapter, and the trained adapter. REFUSED: prefix on every usage error, exit 2.
#
# Settings come from the environment, each with its default:
#   MODEL=google/gemma-4-26B-A4B-it  MODEL_REVISION=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
#   OUT_DIR=/tmp/ft_gemma_judge  PORT=8000  ADAPTER=RoosterCogburn77/nodehome-gemma4-26b-a4b-calendar-exact (public repo id; token-free download into $OUT_DIR/adapter if not a local dir)
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL="${MODEL:-google/gemma-4-26B-A4B-it}"
MODEL_REVISION="${MODEL_REVISION:-4d7ae4984b7db7de8f8457170b3f1a419ee76d52}"
OUT_DIR="${OUT_DIR:-/tmp/ft_gemma_judge}"
PORT="${PORT:-8000}"
ADAPTER="${ADAPTER:-RoosterCogburn77/nodehome-gemma4-26b-a4b-calendar-exact}"
PREFLIGHT=0

# ---- arguments -------------------------------------------------------------------------------
while [ $# -gt 0 ]; do
  case "$1" in
    --preflight) PREFLIGHT=1; shift ;;
    --adapter)   [ $# -ge 2 ] || { echo "REFUSED: --adapter needs a value" >&2; exit 2; }; ADAPTER="$2"; shift 2 ;;
    --out-dir)   [ $# -ge 2 ] || { echo "REFUSED: --out-dir needs a value" >&2; exit 2; }; OUT_DIR="$2"; shift 2 ;;
    --port)      [ $# -ge 2 ] || { echo "REFUSED: --port needs a value" >&2; exit 2; }; PORT="$2"; shift 2 ;;
    --model)     [ $# -ge 2 ] || { echo "REFUSED: --model needs a value" >&2; exit 2; }; MODEL="$2"; shift 2 ;;
    --revision)  [ $# -ge 2 ] || { echo "REFUSED: --revision needs a value" >&2; exit 2; }; MODEL_REVISION="$2"; shift 2 ;;
    *) echo "REFUSED: unknown argument $1" >&2; exit 2 ;;
  esac
done

# ---- preflight: offline, no GPU, no network, nothing written ----------------------------------
preflight() {
  command -v python3 >/dev/null 2>&1 || { echo "REFUSED: python3 is absent on this host" >&2; exit 2; }
  for required in ft_gemma/eval_calendar_v1.py ft_gemma/pipeline/calendar_exact.py \
                  ft_gemma/pipeline/sample_and_score.py ft_gemma/data/calendar_exact_v1/MANIFEST.json; do
    [ -f "$REPO/$required" ] || { echo "REFUSED: $REPO/$required is missing: the checkout was not staged" >&2; exit 2; }
  done
  python3 - "$REPO" <<'PY'
import os
import sys

sys.dont_write_bytecode = True  # the checkout is mounted read-only: never write a .pyc beside it
repo = sys.argv[1]
sys.path.insert(0, os.path.join(repo, "ft_gemma"))
sys.path.insert(0, os.path.join(repo, "ft_gemma", "pipeline"))

# 1. the lane's code imports inside this image
import calendar_exact
import sample_and_score
import eval_calendar_v1

# 2. the generated data is whole and matches its manifest (sha256 pinning)
data_dir = os.path.join(repo, "ft_gemma", "data", "calendar_exact_v1")
manifest = eval_calendar_v1.load_manifest(data_dir)
eval_calendar_v1.verify_splits(data_dir, manifest, eval_calendar_v1.SPLITS)

# 3. the verifier's self-checks: the exact answer scores 1, a wrong or missing answer scores 0
item = {"answer_type": "date", "gold": "2013-05-07"}
assert calendar_exact.verify("ANSWER: 2013-05-07", item) == 1, "a correct date must score 1"
assert calendar_exact.verify("ANSWER: 2013-05-08", item) == 0, "a wrong date must score 0"
assert calendar_exact.verify("no answer line here", item) == 0, "a missing answer must score 0"
assert calendar_exact.verify("<|channel>thought\nstep\n<channel|>ANSWER: 2013-05-07", item) == 1, "the thought channel must be seen past"

# 4. the request shape and the completion the verifier sees
body = sample_and_score.request_body(
    "m", "q", {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "max_tokens": 64, "reasoning_effort": "medium"}, 42
)
assert list(body) == ["model", "messages", "temperature", "top_p", "top_k", "max_tokens", "seed", "chat_template_kwargs"], "request key order"
assert sample_and_score.build_completion("think", "ANSWER: 2013-05-07") == "<|channel>thought\nthink\n<channel|>ANSWER: 2013-05-07", "completion shape"
assert calendar_exact.verify(sample_and_score.build_completion("think", "ANSWER: 2013-05-07"), item) == 1, "scored completion"

print("JUDGE_PREFLIGHT_OK")
PY
}

# ---- the judge: serve base + adapter, then the paired eval ------------------------------------
judge() {
  [ -n "$ADAPTER" ] || { echo "REFUSED: --adapter is required for the judge (a path or repo id)" >&2; exit 2; }
  case "$OUT_DIR" in
    /tmp|/tmp/*) ;;
    *) echo "REFUSED: --out-dir must be under /tmp, got $OUT_DIR" >&2; exit 2 ;;
  esac
  command -v vllm >/dev/null 2>&1 || { echo "REFUSED: vllm is absent on this host" >&2; exit 2; }
  command -v curl >/dev/null 2>&1 || { echo "REFUSED: curl is absent on this host" >&2; exit 2; }

  mkdir -p "$OUT_DIR" "$OUT_DIR/tmp"
  export HF_HOME="$OUT_DIR/hf" HF_DATASETS_CACHE="$OUT_DIR/hf/datasets" VLLM_CACHE_ROOT="$OUT_DIR/vllm"
  export TRITON_CACHE_DIR="$OUT_DIR/triton" TORCHINDUCTOR_CACHE_DIR="$OUT_DIR/inductor"
  export XDG_CACHE_HOME="$OUT_DIR/xdg" TMPDIR="$OUT_DIR/tmp"
  unset HF_TOKEN HUGGING_FACE_HUB_TOKEN OPENAI_API_KEY  # token-free: nothing is read or sent

  local template="$REPO/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
  [ -f "$template" ] || { echo "REFUSED: the chat template is missing: $template" >&2; exit 2; }

  # The adapter: a local dir, or a public repo id downloaded token-free into $OUT_DIR/adapter (mirrors
  # halo-ft-gpt-oss/ft_gpt_oss/eval_judge_public.sh). snapshot_download(..., token=False) reads no token.
  LOCAL_ADAPTER="$ADAPTER"
  if [ ! -d "$LOCAL_ADAPTER" ]; then
    LOCAL_ADAPTER="$OUT_DIR/adapter"
    python3 - "$ADAPTER" "$LOCAL_ADAPTER" <<'PYEOF'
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

  echo "judge start model=$MODEL revision=$MODEL_REVISION adapter=$LOCAL_ADAPTER port=$PORT out_dir=$OUT_DIR"
  vllm serve "$MODEL" --revision "$MODEL_REVISION" \
    --enable-lora --max-lora-rank 64 \
    --lora-modules "adapter=$LOCAL_ADAPTER" \
    --served-model-name base \
    --chat-template "$template" \
    --reasoning-parser gemma4 \
    --max-model-len 8192 \
    --host 127.0.0.1 --port "$PORT" > "$OUT_DIR/vllm.log" 2>&1 &
  local vllm_pid=$!
  trap 'kill "$vllm_pid" 2>/dev/null || true' EXIT

  local ready=0
  for _ in $(seq 1 240); do
    if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then ready=1; break; fi
    kill -0 "$vllm_pid" 2>/dev/null || { echo "REFUSED: vllm serve exited early; tail of $OUT_DIR/vllm.log:" >&2; tail -n 20 "$OUT_DIR/vllm.log" >&2; exit 2; }
    sleep 10
  done
  [ "$ready" = 1 ] || { echo "REFUSED: vllm serve did not become ready; tail of $OUT_DIR/vllm.log:" >&2; tail -n 20 "$OUT_DIR/vllm.log" >&2; exit 2; }

  python3 "$REPO/ft_gemma/eval_calendar_v1.py" \
    --base-url "http://127.0.0.1:$PORT/v1" \
    --out-dir "$OUT_DIR" \
    --base-model base \
    --adapter-model adapter \
    --data-dir "$REPO/ft_gemma/data/calendar_exact_v1"
}

if [ "$PREFLIGHT" = 1 ]; then
  preflight
else
  judge
fi