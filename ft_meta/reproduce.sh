#!/usr/bin/env bash
# ft-meta - how the shipped adapter was made, and how to check it. Every step is a real command; the two that need a GPU
# say so. The lane's config ft_meta/configs/offline_grpo_lora_1gpu.yaml is provenance and is never modified.
#
#   bash ft_meta/reproduce.sh verify    # $0: the verifier's golden suite (49 cases) in the pinned serve image
#   bash ft_meta/reproduce.sh data      # $0: the training rows from the public dataset repo, held to their sha256
#   bash ft_meta/reproduce.sh train     # one GPU that holds the base model (the lane used an H200): Stage-3 offline GRPO
#   bash ft_meta/reproduce.sh eval      # one GPU: the public one-command evaluation (base and adapter, paired)
#   bash ft_meta/reproduce.sh all       # verify, data, train, eval, in that order
#
# With FT_META_REPRO_DRY_RUN=1 the train step prints its command and runs nothing.
#
# What was shipped. A LoRA adapter (r 64, alpha 128) on the seven attention and MLP projections of
# meta-models/Muse-Glimmer-30B at revision 1297fd7dfeac4598948a5d15886968435c81c2b7, trained by offline GRPO (Halo's
# scripts/training/grpo/offline.py) on 167 Best-of-N groups that the base model sampled from itself on BIRD train
# questions. A completion scores 1 when it executes against the question's SQLite database and returns the reference
# query's rows, else 0. Epoch 2 (global step 154 of 154) is the shipped checkpoint, RoosterCogburn77/ft-meta-adapter.
# It ships as an adapter and is served with --enable-lora: merging it into bf16 weights does not reproduce its forward
# (the lane README has the measurement).
#
# The verifier's environment is pinned. Every reward and every evaluation number of this lane comes from
# pipeline/sql_verifier.py running INSIDE public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 (Python 3.12.3, SQLite
# 3.45.1). Its budget is an instruction count, and another SQLite build scores a few heavy queries differently (a host
# re-score on a workstation's SQLite 3.54.1 disagreed with the jobs on 18 of 1,336 kept completions). Run the checks there.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # the checkout root
LANE="$REPO_ROOT/ft_meta"
SERVE_IMAGE="${FT_META_SERVE_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}"
DATASET_REPO="${FT_META_DATASET_REPO:-RoosterCogburn77/ft-meta-grpo}"
HUB="${FT_META_HUB_BASE_URL:-https://huggingface.co}"
ROWS_NAME=offline_grpo_mixed_merged.jsonl
ROWS_SHA256=f91c36c00e367c1f74bf5fb3795f031ed2318236e3bb438ce19e6691c45a8c10   # the MANIFEST the training job verified
CONFIG=offline_grpo_lora_1gpu.yaml
WORK="${FT_META_REPRO_WORK:-/tmp/ft_meta_reproduce}"   # outside the checkout, like every output of this script
DRY_RUN="${FT_META_REPRO_DRY_RUN:-0}"

usage() { sed -n '/^#   bash ft_meta\/reproduce.sh verify/,/^# With FT_META_REPRO_DRY_RUN/p' "${BASH_SOURCE[0]}"; }

step="${1:-}"
case "$step" in
  verify)
    # The verifier is a library with no command line; its golden suite is the runnable check (it must print
    # "SUMMARY failures=0"). Run it INSIDE the pinned image: on any other system this step says so and stops.
    if [ -f /.dockerenv ] && python3 -c "import sqlite3, sys; sys.exit(0 if sqlite3.sqlite_version_info[:2] == (3, 45) else 1)" 2>/dev/null; then
      python3 -B "$LANE/pipeline/test_sql_verifier_golden.py"
    else
      echo "verify runs inside $SERVE_IMAGE (Python 3.12.3, SQLite 3.45.1); this system is not that image" >&2
      echo "  docker run --rm -v <checkout>/ft_meta:/ft_meta:ro -w /tmp --entrypoint python3 $SERVE_IMAGE -B /ft_meta/pipeline/test_sql_verifier_golden.py" >&2
      exit 3
    fi
    ;;

  data)
    # The training rows, from the public dataset repo, with no token. Held to the sha256 the training job verified.
    mkdir -p "$WORK"
    python3 - "$WORK/$ROWS_NAME" "$HUB" "$DATASET_REPO" "$ROWS_NAME" "$ROWS_SHA256" <<'PYEOF'
import hashlib
import sys
import urllib.request
from pathlib import Path

dest, hub, repo, name, want = sys.argv[1:6]
url = f"{hub}/datasets/{repo}/resolve/main/stage3/{name}"
request = urllib.request.Request(url, headers={"User-Agent": "ft-meta-reproduce/1.0"})  # no credential is read or sent
with urllib.request.urlopen(request, timeout=600) as response, open(dest + ".part", "wb") as out:
    h = hashlib.sha256()
    while True:
        chunk = response.read(1 << 22)
        if not chunk:
            break
        h.update(chunk)
        out.write(chunk)
got = h.hexdigest()
if got != want:
    Path(dest + ".part").unlink(missing_ok=True)
    raise SystemExit(f"REFUSED: {name} fetched with sha256 {got}; the training job verified {want}")
Path(dest + ".part").replace(dest)
print(f"training rows: {dest} ({Path(dest).stat().st_size:,} bytes, sha256 {got})")
PYEOF
    ;;

  train)
    # One GPU. The lane's config names the dataset at the bucket mount path its job ran with; a rerun points that ONE
    # line of a copy under /tmp at the fetched rows. The lane's own config is not modified.
    if [ ! -f "$WORK/$ROWS_NAME" ]; then
      bash "${BASH_SOURCE[0]}" data
    fi
    mkdir -p "$WORK"
    sed "s#- /outputs/ft_meta/data/stage3/$ROWS_NAME#- $WORK/$ROWS_NAME#" "$LANE/configs/$CONFIG" > "$WORK/$CONFIG"
    if ! grep -qxF -- "- $WORK/$ROWS_NAME" "$WORK/$CONFIG"; then
      echo "REFUSED: the config copy does not name the fetched rows (the lane's config changed?)" >&2
      exit 3
    fi
    if diff <(grep -vxF -- "- $WORK/$ROWS_NAME" "$WORK/$CONFIG") <(grep -vxF -- "- /outputs/ft_meta/data/stage3/$ROWS_NAME" "$LANE/configs/$CONFIG") >/dev/null; then
      echo "config: a copy of ft_meta/configs/$CONFIG with one line changed (the dataset path); everything else identical"
    else
      echo "REFUSED: the config copy differs from the lane's config by more than the dataset line" >&2
      exit 3
    fi
    CMD=(torchrun --nproc_per_node=1 scripts/training/grpo/offline.py "$WORK/$CONFIG")
    echo "in $REPO_ROOT: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${CMD[*]}"
    if [ "$DRY_RUN" = "1" ]; then
      echo "DRY RUN: nothing was trained"
      exit 0
    fi
    (cd "$REPO_ROOT" && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 "${CMD[@]}")
    ;;

  eval)
    exec bash "$LANE/jobs/eval_public.sh" --out-dir /tmp/ft_meta_eval --dataset-repo "$DATASET_REPO"
    ;;

  all)
    for s in verify data train eval; do
      bash "${BASH_SOURCE[0]}" "$s"
    done
    ;;

  -h|--help|"")
    usage
    ;;

  *)
    echo "REFUSED: unknown step '$step'" >&2
    usage >&2
    exit 2
    ;;
esac
