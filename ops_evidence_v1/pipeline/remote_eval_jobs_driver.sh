#!/usr/bin/env bash
# remote_eval_jobs_driver.sh <arm> <model> — runs INSIDE an HF Jobs container on the Halo vLLM image
# (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0). Starts vLLM on 127.0.0.1:8000, runs the eval_ops.py
# suites against it, and writes /outputs/eval_out/<arm>/ (the bucket mount) ending with MANIFEST.json
# (bytes + sha256 per file). Loud throughout; exits non-zero on any failure so the orchestrator can never
# mistake a partial run for a finished one. Needs no token: the base is public, the SFT checkpoint is
# bucket-mounted. Written 2026-12-01 (GLM) as the manifest-valid eval lane (RTX 6000 PRO).
set -euo pipefail
ARM="${1:?usage: remote_eval_jobs_driver.sh <arm> <model>}"
MODEL="${2:?usage: remote_eval_jobs_driver.sh <arm> <model>}"
OUT="/outputs/eval_out/$ARM"
mkdir -p "$OUT"
echo "[driver] arm=$ARM model=$MODEL"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --dtype auto --max-model-len 8192 \
  --gpu-memory-utilization 0.85 --enable-prefix-caching --generation-config vllm > "$OUT/vllm.log" 2>&1 &
VPID=$!
trap 'kill "$VPID" 2>/dev/null || true' EXIT

python3 - "$OUT" <<'PY'
import time, urllib.request, sys, pathlib
out = pathlib.Path(sys.argv[1])
t0 = time.time()
while time.time() - t0 < 900:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3) as r:
            if r.status == 200:
                print("vLLM READY:", r.read().decode()[:200], flush=True); sys.exit(0)
    except Exception:
        pass
    if int(time.time() - t0) % 30 < 5:
        print(f"[wait] vLLM starting ({int(time.time() - t0)}s)...", flush=True)
    time.sleep(5)
print("vLLM readiness timeout — tail of vllm.log:", flush=True)
print((out / "vllm.log").read_text(errors="replace")[-2000:], flush=True)
sys.exit(1)
PY

run_eval() {  # tag mode input temperature seeds
  echo "[eval] $1 ($2, T=$4, seeds=$5)"
  python3 /pipeline/eval_ops.py eval --base-url http://127.0.0.1:8000/v1 --model "$MODEL" \
    --input "/pipeline/data/$3" --out-dir "$OUT" --tag "$1" --mode "$2" --temperature "$4" --top-k 20 --seeds "$5" \
    --concurrency 16 | tail -n 45
}
for s in eval_id_120 eval_ood_120 eval_real_wsl_30 eval_counterfactual_40pairs eval_perturbed_60; do
  run_eval "${ARM}_${s}_t07_3seed" ops "$s.jsonl" 0.7 42,137,2026
  run_eval "${ARM}_${s}_t00_greedy" ops "$s.jsonl" 0.0 42
done
run_eval "${ARM}_eval_canary_100_t00" canary eval_canary_100.jsonl 0.0 42

python3 - "$OUT" <<'PY'
import hashlib, json, pathlib, sys
out = pathlib.Path(sys.argv[1]); m = {}
for p in sorted(out.iterdir()):
    if p.is_file() and p.name != "MANIFEST.json" and p.name != "vllm.log":
        b = p.read_bytes(); m[p.name] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
(out / "MANIFEST.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
print("MANIFEST:", json.dumps({k: v["bytes"] for k, v in m.items()}), flush=True)
n_sum = sum(1 for k in m if k.endswith("_summary.json"))
assert n_sum >= 11, f"expected >= 11 summaries, got {n_sum}"
assert all(v["bytes"] > 0 for v in m.values()), "empty file in manifest"
print(f"[driver] MANIFEST OK: {len(m)} files, {n_sum} summaries", flush=True)
PY
echo "[driver] $ARM done: $(ls -1 "$OUT" | wc -l) files under $OUT"
