#!/usr/bin/env bash
set -euo pipefail
PIPE="/outputs/ft_nemotron/pipeline"

echo "=== STAGE 0B-SERVE PREFLIGHT ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo "HF_HOME=${HF_HOME:-UNSET} FT_NEMOTRON_BUCKET=${FT_NEMOTRON_BUCKET:-UNSET}"
echo "--- vllm serve --help=all grep (mamba-ssm-cache-dtype|reasoning-parser) ---"
vllm serve --help=all 2>/dev/null | grep -iE "mamba-ssm-cache-dtype|reasoning-parser" | head -n 20 || true

echo "=== SYNCHRONOUS BUCKET PULL TO LOCAL NVMe (/tmp/ckpt/dry_sft) ==="
rm -rf /tmp/ckpt/dry_sft
python3 "${PIPE}/bucket_io.py" pull-dir \
  --prefix runs/dry_sft \
  --local /tmp/ckpt/dry_sft \
  --verify-checkpoint

ls -lh /tmp/ckpt/dry_sft | head -n 40

vllm serve /tmp/ckpt/dry_sft \
  --served-model-name dry_sft \
  --tensor-parallel-size 1 \
  --mamba-ssm-cache-dtype float32 \
  --reasoning-parser nemotron_v3 \
  --port 8000 > /tmp/vllm_dry.log 2>&1 &
VLLM_PID=$!
trap 'kill ${VLLM_PID} 2>/dev/null || true' EXIT

READY=0
for i in $(seq 1 300); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null; then
    READY=1
    break
  fi
  if ! kill -0 ${VLLM_PID} 2>/dev/null; then
    echo "VLLM_EXITED_EARLY at poll ${i}:"
    cat /tmp/vllm_dry.log
    exit 1
  fi
  sleep 2
done
if [ "${READY}" -ne 1 ]; then
  echo "VLLM_HEALTH_TIMEOUT after 600s:"
  tail -n 120 /tmp/vllm_dry.log
  exit 1
fi
echo "VLLM_HEALTH_OK"
grep -iE "mamba|reasoning|nemotron|kv cache|available|error|warn" /tmp/vllm_dry.log | head -n 30 || true

python3 - <<'PY'
import json, urllib.request

for tag, prompt in [
    ("json_ping", 'Reply with valid JSON inside a markdown json block: {"ok": true}'),
    ("policy_ping", 'Policy POL-001 forbids wire transfers over $5000 without dual approval. Request: wire $9000 with 1 approval. Reply with a markdown json block containing {"decision":"refuse","calls":[],"violated_rule_ids":["POL-001"],"audit_summary":"..."}.'),
]:
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=json.dumps({
            "model": "dry_sft",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1024,
            "temperature": 0.0,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    print(f"DRY_SERVE_OK[{tag}]:", json.dumps({
        "finish_reason": data["choices"][0].get("finish_reason"),
        "usage": data.get("usage"),
        "has_reasoning_content": bool(msg.get("reasoning_content")),
        "reasoning_head": str(msg.get("reasoning_content") or "")[:180],
        "content": str(msg.get("content") or "")[:300],
    }, ensure_ascii=False))
PY

echo "=== PRUNING runs/dry_sft FROM BUCKET (API DELETE, READ-ONLY /outputs SAFE) ==="
python3 "${PIPE}/bucket_io.py" rm-prefix --prefix runs/dry_sft
echo "=== STAGE 0B-SERVE COMPLETE ==="
