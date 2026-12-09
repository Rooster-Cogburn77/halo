#!/usr/bin/env bash
# ft-meta: the public one-command evaluation. Zero token, no private bucket, nothing installed, nothing written inside
# the checkout: every output goes under --out-dir, which must sit inside /tmp.
#
#   bash ft_meta/jobs/eval_public.sh [--out-dir /tmp/ft_meta_eval] [--adapter-repo RoosterCogburn77/ft-meta-adapter]
#       [--dataset-repo RoosterCogburn77/ft-meta-grpo] [--suites bird,ood,b4v3] [--mode both|base|adapter]
#
# What it does, in order:
#   1. Stages the evaluation data under $OUT_DIR/data (pipeline/prepare_public_eval_data.py) and stops on any file
#      that does not match its recorded sha256: items and MANIFESTs, the 72 B4 v3 databases and bird_probe's
#      card_games.sqlite come from the public dataset repo; the other nine BIRD databases and the twenty Spider
#      databases come from their pinned official archives. One route per file. Measured Dec 8 inside the serve image
#      with no token: 135 s, 2.3 GB under $OUT_DIR.
#   2. Serves the base model at the pinned revision with the adapter as a LoRA module named grpo_ep2, with the serve line
#      the lane's own evaluations ran, and waits for /health.
#   3. Scores the base and the adapter on each suite: sampled (seeds 42,137,2026; temperature 0.7; top-k 20) and greedy
#      (temperature 0; seed 42) at an 8,192-token cap, the adapter paired against the base through --baseline-verdicts.
#   4. Prints one summary for both arms and writes it to $OUT_DIR/summary.json.
# The verifier runs wherever this script runs. The lane's numbers come from the Halo serve image
# public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 (SQLite 3.45.1); another SQLite build can score a few heavy queries
# differently. It needs one GPU that holds the base model (the lane used an H200).
# Exit 0 = every arm scored; 2 = usage (an output directory outside /tmp, an unknown mode); 3 = data not staged or a
# template missing; 1 = a server that did not come up, or an arm that failed.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # ft_meta/
PIPE="$ROOT_DIR/pipeline"
TEMPLATE="$ROOT_DIR/muse-glimmer-reasoning-effort.jinja"
MODEL=meta-models/Muse-Glimmer-30B
REVISION=1297fd7dfeac4598948a5d15886968435c81c2b7
CAP=8192
WORKERS="${FT_META_EVAL_WORKERS:-32}"

OUT_DIR=/tmp/ft_meta_eval
ADAPTER_REPO=RoosterCogburn77/ft-meta-adapter
DATASET_REPO=RoosterCogburn77/ft-meta-grpo
SUITES=bird,ood,b4v3
MODE=both
while [ "$#" -gt 0 ]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --adapter-repo) ADAPTER_REPO="$2"; shift 2 ;;
    --dataset-repo) DATASET_REPO="$2"; shift 2 ;;
    --suites) SUITES="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    -h|--help) sed -n '2,13p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "REFUSED: unknown argument '$1'" >&2; exit 2 ;;
  esac
done
case "$OUT_DIR" in
  /tmp/*) ;;
  *) echo "REFUSED: --out-dir must sit inside /tmp (got '$OUT_DIR'); nothing is written inside the checkout" >&2; exit 2 ;;
esac
if [[ "$OUT_DIR" == *..* ]]; then
  echo "REFUSED: --out-dir must not contain '..' (got '$OUT_DIR')" >&2
  exit 2
fi
case "$MODE" in
  both|base|adapter) ;;
  *) echo "REFUSED: --mode must be both, base or adapter (got '$MODE')" >&2; exit 2 ;;
esac
if [ ! -f "$TEMPLATE" ]; then
  echo "MISSING the pinned chat template at $TEMPLATE" >&2
  exit 3
fi

# Zero token, whatever the environment holds; and nothing written to the home folder or the checkout either.
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN HF_API_TOKEN OPENAI_API_KEY || true
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HOME="$OUT_DIR/hf_home" VLLM_CACHE_ROOT="$OUT_DIR/vllm_cache" TRITON_CACHE_DIR="$OUT_DIR/triton_cache" TORCHINDUCTOR_CACHE_DIR="$OUT_DIR/inductor_cache"
mkdir -p "$OUT_DIR"

echo "=== PUBLIC_EVAL STEP=data ADAPTER=${ADAPTER_REPO} DATASET=${DATASET_REPO} SUITES=${SUITES} ==="
if ! python3 "$PIPE/prepare_public_eval_data.py" --out-dir "$OUT_DIR/data" --dataset-repo "$DATASET_REPO" --suites "$SUITES"; then
  echo "REFUSED: the evaluation data could not be staged and verified; see the line above" >&2
  if [ -f "$OUT_DIR/data/CARD_GAMES_MISMATCH.json" ]; then
    echo "--- CARD_GAMES_MISMATCH.json ---" >&2
    cat "$OUT_DIR/data/CARD_GAMES_MISMATCH.json" >&2
  fi
  exit 3
fi
DATA="$OUT_DIR/data"
manifest_value() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }

VLLM_PID=""
cleanup() {
  if [ -n "${VLLM_PID}" ]; then
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "=== PUBLIC_EVAL STEP=serve MODEL=${MODEL} REVISION=${REVISION} ==="
CMD=(vllm serve "${MODEL}" --revision "${REVISION}"
  --enable-lora --max-lora-rank 64
  --lora-modules "grpo_ep2=${ADAPTER_REPO}"
  --chat-template "${TEMPLATE}"
  --reasoning-parser muse_glimmer --tool-call-parser muse_glimmer
  --served-model-name base --max-model-len 16384)
"${CMD[@]}" > "${OUT_DIR}/vllm.log" 2>&1 &
VLLM_PID=$!
READY=0
for _ in $(seq 1 240); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then READY=1; break; fi
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then tail -n 60 "${OUT_DIR}/vllm.log"; exit 1; fi
  sleep 10
done
if [ "${READY}" -ne 1 ]; then tail -n 60 "${OUT_DIR}/vllm.log"; exit 1; fi
echo "server healthy"

rc=0
# run_arm <arm> <out_subdir> <baseline_verdicts_or_empty> [eval_model_cli args...]
run_arm() {
  local arm="$1" out="$2" baseline="$3"
  shift 3
  local cli=(
    python3 "$PIPE/eval_model_cli.py"
    --base-url http://127.0.0.1:8000/v1
    --arm "$arm"
    --max-tokens "$CAP"
    --reasoning-tokenizer-model "$MODEL"
    --reasoning-tokenizer-revision "$REVISION"
    --out-dir "$OUT_DIR/$out"
    --workers "$WORKERS"
  )
  if [ -n "$baseline" ]; then
    cli+=(--baseline-verdicts "$baseline")
  fi
  local t0=$SECONDS arm_rc=0
  "${cli[@]}" "$@" || arm_rc=$?
  echo "arm done: $out rc=$arm_rc in $((SECONDS - t0))s"
  return "$arm_rc"
}

# one_suite <prefix> [eval_model_cli args...]: base, then grpo_ep2 paired against it: sampled, then greedy.
one_suite() {
  local prefix="$1"
  shift 1
  if [ "$MODE" != "adapter" ]; then
    run_arm base "${prefix}_base_sampled" "" --seeds 42,137,2026 --temperature 0.7 --top-k 20 "$@" || rc=1
    run_arm base "${prefix}_base_greedy" "" --temperature 0 --seeds 42 "$@" || rc=1
  fi
  if [ "$MODE" != "base" ]; then
    local bs="" bg=""
    if [ "$MODE" = "both" ]; then
      bs="$OUT_DIR/${prefix}_base_sampled/verdicts.jsonl"
      bg="$OUT_DIR/${prefix}_base_greedy/verdicts.jsonl"
    fi
    run_arm grpo_ep2 "${prefix}_ep2_sampled" "$bs" --seeds 42,137,2026 --temperature 0.7 --top-k 20 "$@" || rc=1
    run_arm grpo_ep2 "${prefix}_ep2_greedy" "$bg" --temperature 0 --seeds 42 "$@" || rc=1
  fi
}

for suite in $(echo "$SUITES" | tr ',' ' '); do
  echo "=== PUBLIC_EVAL SUITE=${suite} MODEL=${MODEL} ADAPTER=${ADAPTER_REPO} ==="
  case "$suite" in
    bird)
      one_suite bird --suites bird --data-url "$DATA/bird_probe" --data-sha256 "$(manifest_value "$DATA/bird_probe/MANIFEST.json" dataset_sha256)" ;;
    ood)
      one_suite ood --suites probe --data-url "$DATA/probe_oodreal" --items-filename items_probe.jsonl \
        --data-sha256 "$(manifest_value "$DATA/probe_oodreal/MANIFEST.json" probe_sha256)" --ood-column-permutation ;;
    b4v3)
      one_suite b4v3 --suites probe --data-url "$DATA/probe_b4_v3" --data-sha256 "$(manifest_value "$DATA/probe_b4_v3/MANIFEST.json" dataset_sha256)" ;;
    *)
      echo "REFUSED: unknown suite '$suite' (known: bird, ood, b4v3)" >&2
      exit 2 ;;
  esac
done

echo "--- consolidated summary: base and the adapter, sampled (seeds 42,137,2026) and greedy (seed 42) ---"
python3 - "$OUT_DIR" <<'PYEOF'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
summary = {}
for path in sorted(root.glob("*/results.json")):
    r = json.loads(path.read_text(encoding="utf-8"))
    summary[path.parent.name] = {
        "arm": r.get("arm"), "seeds": r.get("seeds"), "temperature": r.get("temperature"), "max_tokens": r.get("max_tokens"),
        "n": r.get("n_scored"), "pass": r.get("per_suite_mean"), "pass_ci95": r.get("per_suite_item_bootstrap_ci95"),
        "delta_vs_base_mean": r.get("paired_delta_mean_vs_baseline"), "delta_vs_base_ci95": r.get("paired_delta_ci95_vs_baseline"),
        "truncated": r.get("length_truncated_count"), "http_errors": r.get("http_error_count"),
    }
    print(json.dumps({"arm_dir": path.parent.name, **summary[path.parent.name]}))
(root / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
PYEOF

kill "${VLLM_PID}" 2>/dev/null || true
wait "${VLLM_PID}" 2>/dev/null || true
VLLM_PID=""
echo "PUBLIC_EVAL_RC=$rc"
echo "=== PUBLIC_EVAL_COMPLETE OUT=${OUT_DIR} ==="
exit "$rc"
