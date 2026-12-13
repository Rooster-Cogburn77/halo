#!/usr/bin/env bash
# ft_inkling/eval_judge_public.sh: the judge's one command, run INSIDE the public Halo image of the lane's base
# release (public.ecr.aws/whitecircle/halo:hopper-1.3.0), from the repository root. No docker, no token, and nothing
# written outside /tmp: the base model and the published adapter are read from the Hugging Face Hub anonymously.
#
#   bash ft_inkling/eval_judge_public.sh            the paired eval: base against the adapter, the exact verifier
#   bash ft_inkling/eval_judge_public.sh --check    the same paths without the weights: data, tokenizer, arguments
#
# It scores the lane's own `eval_seen` items, greedily, at effort low with the pre-registration's cap and batch, and
# writes verdicts, summary and the paired comparison under /tmp/ft_inkling_judge/. The adapter defaults to the lane's
# public repository (RoosterCogburn77/nodehome-inkling2-mini-policy-adjudicate), fetched with token=False; pass
# ADAPTER=<repo> to score another.
#
# SLICE defaults to `eval_seen:8`, the judge budget's scale: its point is listed in the manifest's `result.points`,
# derived at packaging from the run's own pulled verdicts for those eight items. SLICE="" scores the whole split (the
# pre-registration's 76 items) for a full rerun.
set -euo pipefail

MODEL="${MODEL:-thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9}"
ADAPTER="${ADAPTER:-RoosterCogburn77/nodehome-inkling2-mini-policy-adjudicate-r4}"
DATA_DIR="${DATA_DIR:-/tmp/ft_inkling_judge/data}"
OUT_DIR="${OUT_DIR:-/tmp/ft_inkling_judge/eval}"
SPLIT="${SPLIT:-eval_seen}"
SLICE="${SLICE:-eval_seen:8}"  # eight items: two arms in a few minutes, the judging budget's own scale
CHECK=0
[ "${1:-}" = "--check" ] && CHECK=1

mkdir -p "$OUT_DIR"
python3 ft_inkling/adjudicate_v1.py --out-dir "$DATA_DIR" --check
if [ "$CHECK" = 1 ]; then
  python3 - "$MODEL" <<'PY'
import sys
from transformers import AutoTokenizer

model, _, revision = sys.argv[1].partition("@")
try:
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision or None)
    print("JUDGE_CHECK_OK tokenizer", tokenizer.__class__.__name__, "| model", model, "at", revision, "| adapter read anonymously at run")
except Exception as exc:  # an offline preflight (--network none): data and args are still checked below
    print("JUDGE_CHECK_OK offline:", type(exc).__name__, "— the tokenizer and adapter are read from the public Hub at run")
PY
  echo "JUDGE_CHECK_OK data and arguments resolve; the weights and the adapter are the run's, read anonymously"
  exit 0
fi
# The adapter is fetched anonymously (token=False) into the cache; the engine reads that local directory, so the run
# needs no token and works from the public repository alone.
ADAPTER_DIR="$(python3 - "$ADAPTER" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(repo_id=sys.argv[1], token=False))
PY
)"
echo "JUDGE_ADAPTER_OK $ADAPTER_DIR"
for arm in base trained; do
  engine="transformers:$MODEL"
  [ "$arm" = trained ] && engine="transformers:$MODEL:$ADAPTER_DIR"
  python3 ft_inkling/eval_model_cli.py run --engine "$engine" --data "$DATA_DIR" --splits "$SPLIT" --slice "$SLICE" \
    --seeds "" --max-new-tokens 2048 --batch-size 8 --reasoning-effort low --out-dir "$OUT_DIR/$arm"
done
python3 ft_inkling/eval_model_cli.py summarize --base "$OUT_DIR/base" --trained "$OUT_DIR/trained" --out "$OUT_DIR/comparison.json"
echo "JUDGE_EVAL_OK $OUT_DIR/comparison.json"
