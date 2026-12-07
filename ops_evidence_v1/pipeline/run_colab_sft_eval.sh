#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export COLAB_CLI_ASSIGN_RETRIES=10
export COLAB_CLI_RETRY_BACKOFF=30

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="$BASE/data"
RES="$BASE/results/base_vs_sft_l4"
ENV_FILE="${HALO_ENV:-$(cd "$BASE/../.." && pwd)/.env}"
mkdir -p "$RES"
SESSION="halo-eval-sft"
CREATED=0
VERIFIED=0

if [ -n "$(ls -A "$RES" 2>/dev/null || true)" ]; then
  ARCH="$BASE/results/base_vs_sft_l4_prev_$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$ARCH"
  mv "$RES"/* "$ARCH"/
  echo "[eval-l4] Archived stale results to $ARCH"
fi

c_up() { colab upload -s "$SESSION" "$1" "$2"; }
c_dn() { colab download -s "$SESSION" "$1" "$2"; }

cleanup() {
  rm -f /tmp/hf_tok.txt
  if [ "$CREATED" -eq 1 ]; then
    if [ "$VERIFIED" -eq 1 ]; then
      echo "[cleanup] All manifest files verified byte+sha256 exact. Stopping $SESSION..."
      colab stop -s "$SESSION"
    else
      echo "[cleanup] WARNING: verification incomplete — leaving $SESSION running for rescue!"
    fi
  fi
  echo "[cleanup] colab sessions:"
  colab sessions || true
  echo "[cleanup] colab usage:"
  colab usage || true
}
trap cleanup EXIT

# Prefer fine-grained read-only HF_READ_TOKEN (env or .env); fall back to HF_TOKEN if absent. Never print token value.
umask 077
python3 - "$ENV_FILE" /tmp/hf_tok.txt <<'PY'
import os, pathlib, sys
env_p = pathlib.Path(sys.argv[1])
out_p = pathlib.Path(sys.argv[2])
vals = {}
if env_p.exists():
    for ln in env_p.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if "=" in ln and not ln.startswith("#"):
            k, v = ln.split("=", 1)
            vals[k.strip()] = v.strip().strip('"').strip("'")
for key in ("HF_READ_TOKEN", "HF_TOKEN"):
    tok = os.environ.get(key) or vals.get(key, "")
    if tok.startswith("hf_"):
        out_p.write_text(tok, encoding="utf-8")
        print(f"[eval-l4] Selected ephemeral HF auth key: {key} (value redacted)", flush=True)
        sys.exit(0)
print("ERROR: Neither HF_READ_TOKEN nor HF_TOKEN found in env or .env", file=sys.stderr)
sys.exit(1)
PY

echo "[eval-l4] Pre-run colab usage:"
colab usage
echo "[eval-l4] Creating L4 session '$SESSION'..."
for attempt in 1 2 3; do
  if colab new -s "$SESSION" --gpu L4; then
    CREATED=1
    break
  fi
  echo "[eval-l4] L4 assign attempt $attempt failed; retrying in 20s..."
  sleep 20
done
if [ "$CREATED" -ne 1 ]; then
  echo "ERROR: Could not allocate Colab L4 after 3 outer attempts." >&2
  exit 1
fi

colab status -s "$SESSION"
colab usage

echo "[eval-l4] Uploading ephemeral HF token + scripts + eval datasets..."
c_up /tmp/hf_tok.txt /tmp/hf_tok.txt
rm -f /tmp/hf_tok.txt
c_up "$BASE/eval_ops.py" /content/eval_ops.py
c_up "$DATA/eval_id_120.jsonl" /content/eval_id_120.jsonl
c_up "$DATA/eval_ood_120.jsonl" /content/eval_ood_120.jsonl
c_up "$DATA/eval_real_wsl_30.jsonl" /content/eval_real_wsl_30.jsonl
c_up "$DATA/eval_counterfactual_40pairs.jsonl" /content/eval_counterfactual_40pairs.jsonl
c_up "$DATA/eval_perturbed_60.jsonl" /content/eval_perturbed_60.jsonl
c_up "$DATA/eval_canary_100.jsonl" /content/eval_canary_100.jsonl
c_up "$DATA/grpo_train.jsonl" /content/grpo_train.jsonl

echo "[eval-l4] Executing paired Base vs SFT eval + post-SFT GRPO probes (timeout 1800s)..."
colab exec -s "$SESSION" --timeout 1800 -f "$BASE/remote_eval_driver.py"

echo "[eval-l4] Downloading MANIFEST.json loudly..."
c_dn /content/eval_out/MANIFEST.json "$RES/MANIFEST.json"

echo "[eval-l4] Downloading and verifying every file listed in MANIFEST.json..."
python3 - "$RES/MANIFEST.json" "$RES" "$SESSION" <<'PY'
import hashlib, json, pathlib, subprocess, sys
manifest = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
res_dir = pathlib.Path(sys.argv[2])
session = sys.argv[3]
failed = []
for name, meta in sorted(manifest.items()):
    dst = res_dir / name
    cmd = ["colab", "download", "-s", session, f"/content/eval_out/{name}", str(dst)]
    rc = subprocess.run(cmd).returncode
    if rc != 0 or not dst.exists():
        failed.append(f"{name}: download rc={rc}")
        continue
    b = dst.read_bytes()
    sha = hashlib.sha256(b).hexdigest()
    if len(b) != meta["bytes"] or sha != meta["sha256"]:
        failed.append(f"{name}: mismatch local=({len(b)},{sha[:12]}) vs vm=({meta['bytes']},{meta['sha256'][:12]})")
    else:
        print(f"[verified] {name}: {len(b)} B sha256={sha[:12]} OK", flush=True)
if failed:
    print("DOWNLOAD/VERIFICATION FAILURES:", failed, file=sys.stderr, flush=True)
    sys.exit(2)
print(f"ALL {len(manifest)} FILES VERIFIED BYTE-EXACT + SHA256-EXACT!", flush=True)
PY
VERIFIED=1
