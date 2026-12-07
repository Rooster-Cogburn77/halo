#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RES="$BASE/results"
mkdir -p "$RES"
SESSION="halo-probe"
CREATED=0

DN_FLAG=""
if colab download --help 2>&1 | grep -q -- "-s"; then
  DN_FLAG="-s"
fi
UP_FLAG=""
if colab upload --help 2>&1 | grep -q -- "-s"; then
  UP_FLAG="-s"
fi

c_up() {
  if [ -n "$UP_FLAG" ]; then
    colab upload -s "$SESSION" "$1" "$2"
  else
    colab upload "$SESSION" "$1" "$2"
  fi
}

c_dn() {
  if [ -n "$DN_FLAG" ]; then
    colab download -s "$SESSION" "$1" "$2"
  else
    colab download "$SESSION" "$1" "$2"
  fi
}

cleanup() {
  if [ "$CREATED" -eq 1 ]; then
    c_dn /content/vllm.log "$RES/vllm.log" >/dev/null 2>&1 || true
    echo "[cleanup] Stopping $SESSION..."
    colab stop -s "$SESSION" || true
  fi
  echo "[cleanup] colab sessions:"
  colab sessions || true
  echo "[cleanup] colab usage:"
  colab usage || true
}
trap cleanup EXIT

echo "[probe] Pre-run colab usage:"
colab usage
echo "[probe] Creating L4 session '$SESSION'..."
colab new -s "$SESSION" --gpu L4
CREATED=1
colab status -s "$SESSION"
colab usage

echo "[probe] Uploading ops_probe.py and probe_120.jsonl..."
c_up "$BASE/ops_probe.py" /content/ops_probe.py
c_up "$BASE/probe_120.jsonl" /content/probe_120.jsonl

echo "[probe] Running remote vLLM + greedy/n=8 learnability probe..."
colab exec -s "$SESSION" --timeout 900 -f "$BASE/remote_driver.py"

echo "[probe] Downloading results..."
c_dn /content/out/probe_120_summary.json "$RES/probe_120_summary.json"
c_dn /content/out/probe_120_greedy.jsonl "$RES/probe_120_greedy.jsonl"
c_dn /content/out/probe_120_n8.jsonl "$RES/probe_120_n8.jsonl"
c_dn /content/vllm.log "$RES/vllm.log" || true
echo "[probe] Download complete."
