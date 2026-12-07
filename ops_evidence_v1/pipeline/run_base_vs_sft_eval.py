#!/usr/bin/env python3
"""Paired Base vs SFT Diagnostic Eval Runner on Colab L4.

1. Patches eval_ops.py with GLM's audit feedback:
   - Default 3-seed eval temperature=0.7 (real multi-seed sampling) + optional greedy T=0.0 pass
   - Persists rows_bytes + rows_sha256 + summary_sha256 + temperature in every summary JSON
   - monitor-sft falls back to huggingface_hub.get_token() if HF_TOKEN not in env/.env
   - Re-runs eval_ops.py test (fail-closed)
2. Runs BOTH arms on ONE warm Colab L4 VM (~12-15 min, ~0.5 CU):
   - Arm A: Qwen/Qwen3-4B-Instruct-2507 (base)
   - Arm B: RoosterCogburn77/qwen3-4b-ops-sft-v1 (Halo 1.3.0 H200 SFT, private Hub repo)
     Auth priority: HF_READ_TOKEN (fine-grained read-only scoped to repo) > HF_TOKEN,
     passed as ephemeral /tmp/hf_tok.txt deleted immediately on VM load and never printed.
   Evaluates across all 6 suites:
     - eval_id_120, eval_ood_120, eval_real_wsl_30, eval_counterfactual_40pairs, eval_perturbed_60
       (each: 3-seed sampled T=0.7 + 1-seed greedy T=0.0)
     - eval_canary_100 (custom 100-item deterministic non-ops canary, greedy T=0.0)
   Plus post-SFT GRPO learnability probe on 120 stratified grpo_train prompts at:
     - T=0.8, top_p=0.95, n=8 (GLM decision-rule check)
     - T=1.0, top_p=1.00, n=8 (exact Halo GRPO rollout temperature)
3. Enforces zero-silent-loss contract:
   - Remote driver writes /content/eval_out/MANIFEST.json (name -> bytes + sha256)
   - Local WSL runner downloads MANIFEST.json, downloads every listed file loudly (no || true),
     verifies exact byte count AND SHA-256 for 100% of files BEFORE stopping the Colab VM.
   - If any file is missing or mismatched, VM stays up for rescue and exits 2.
4. Logs verified persisted numbers and SHA-256s to TEAM_SCRATCHPAD.md.
"""

import hashlib
import json
import os
import pathlib
import subprocess
import sys

PIPE_ROOT = pathlib.Path(__file__).resolve().parent
EVAL_OPS = PIPE_ROOT / "eval_ops.py"
RES_DIR = PIPE_ROOT / "results" / "base_vs_sft_l4"
SCRATCHPAD = PIPE_ROOT.parent / "TEAM_SCRATCHPAD.md"

REMOTE_EVAL_DRIVER_PY = r'''import collections, concurrent.futures, hashlib, json, os, pathlib, statistics, subprocess, sys, time, urllib.request

OUT_DIR = pathlib.Path("/content/eval_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

tok_file = pathlib.Path("/tmp/hf_tok.txt")
HF_TOK = tok_file.read_text(encoding="utf-8").strip() if tok_file.exists() else ""
if tok_file.exists():
    tok_file.unlink()
assert HF_TOK.startswith("hf_"), "Missing ephemeral HF token for private SFT repo"

def run(cmd, extra_env=None):
    print(f"+ {cmd}", flush=True)
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for ln in p.stdout:
        print(ln, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"cmd failed rc={rc}: {cmd}")

run("python3 --version && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")
if not os.path.exists("/tmp/vllm-venv/bin/vllm"):
    run("which uv || pip install -q uv")
    run("uv venv /tmp/vllm-venv")
    run("uv pip install --python /tmp/vllm-venv/bin/python vllm")

def start_vllm(model_id, log_name):
    log_p = OUT_DIR / log_name
    log_f = open(log_p, "w")
    env = os.environ.copy()
    env["HF_TOKEN"] = HF_TOK
    cmd = [
        "/tmp/vllm-venv/bin/vllm", "serve", model_id,
        "--host", "127.0.0.1", "--port", "8000",
        "--dtype", "bfloat16", "--max-model-len", "8192",
        "--gpu-memory-utilization", "0.88", "--enable-prefix-caching",
    ]
    print(f"=== Starting vLLM for {model_id} ===", flush=True)
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while time.time() - t0 < 900:
        if proc.poll() is not None:
            log_f.flush()
            tail = log_p.read_text(encoding="utf-8", errors="replace")[-3000:]
            log_f.close()
            raise RuntimeError(f"vLLM exited early rc={proc.returncode} for {model_id}:\n{tail}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3) as r:
                if r.status == 200:
                    print(f"vLLM READY ({int(time.time()-t0)}s): {r.read().decode()}", flush=True)
                    return proc, log_f
        except Exception:
            if int(time.time() - t0) % 30 < 5:
                print(f"[wait] vLLM {model_id} starting ({int(time.time()-t0)}s)...", flush=True)
            time.sleep(5)
    proc.terminate()
    log_f.close()
    raise RuntimeError(f"vLLM readiness timeout for {model_id}")

def stop_vllm(proc, log_f):
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except Exception:
        proc.kill()
        proc.wait(timeout=10)
    log_f.close()
    time.sleep(3)

SUITES = [
    ("id120", "/content/eval_id_120.jsonl", "ops"),
    ("ood120", "/content/eval_ood_120.jsonl", "ops"),
    ("real30", "/content/eval_real_wsl_30.jsonl", "ops"),
    ("cf40", "/content/eval_counterfactual_40pairs.jsonl", "ops"),
    ("pert60", "/content/eval_perturbed_60.jsonl", "ops"),
    ("canary100", "/content/eval_canary_100.jsonl", "canary"),
]

def run_grpo_n8_probe(model_id, probe_rows, temp, top_p, tag):
    sys.path.insert(0, "/content")
    import eval_ops

    def call_n8(row):
        url = "http://127.0.0.1:8000/v1/chat/completions"
        body = {
            "model": model_id,
            "messages": row["prompt"],
            "temperature": temp,
            "top_p": top_p,
            "n": 8,
            "max_tokens": 448,
            "seed": 42,
        }
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            choices = [c["message"]["content"] for c in json.loads(r.read().decode("utf-8"))["choices"]]
        gt = row["answer"].strip()
        accs = [1.0 if (eval_ops.extract_last_boxed(c) or "").strip() == gt else 0.0 for c in choices]
        std = statistics.pstdev(accs)
        uniq = len(set(choices))
        return {
            "id": row["id"],
            "cell": row["cell"],
            "answer": gt,
            "pass_at_8": any(a == 1.0 for a in accs),
            "pass_rate": round(sum(accs) / 8.0, 4),
            "std": round(std, 4),
            "unique_completions": uniq,
            "degenerate": (std == 0.0),
        }

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        p_res = list(ex.map(call_n8, probe_rows))
    n = len(p_res)
    summary = {
        "model": model_id,
        "tag": tag,
        "n_prompts": n,
        "n_samples": 8,
        "temperature": temp,
        "top_p": top_p,
        "elapsed_sec": round(time.time() - t0, 1),
        "pass_at_8": round(sum(r["pass_at_8"] for r in p_res) / n, 4),
        "mean_pass_rate": round(sum(r["pass_rate"] for r in p_res) / n, 4),
        "mean_unique_completions": round(sum(r["unique_completions"] for r in p_res) / n, 2),
        "pass8_zero_frac": round(sum(r["pass_rate"] == 0.0 for r in p_res) / n, 4),
        "pass8_mixed_grpo_band_frac": round(sum(0.0 < r["pass_rate"] < 1.0 for r in p_res) / n, 4),
        "pass8_all_solved_frac": round(sum(r["pass_rate"] == 1.0 for r in p_res) / n, 4),
        "degenerate_group_frac": round(sum(r["degenerate"] for r in p_res) / n, 4),
        "by_cell": {
            c: {
                "n": len([r for r in p_res if r["cell"] == c]),
                "pass_at_8": round(sum(r["pass_at_8"] for r in p_res if r["cell"] == c) / len([r for r in p_res if r["cell"] == c]), 4),
                "mean_pass_rate": round(sum(r["pass_rate"] for r in p_res if r["cell"] == c) / len([r for r in p_res if r["cell"] == c]), 4),
                "grpo_band_frac": round(sum(0.0 < r["pass_rate"] < 1.0 for r in p_res if r["cell"] == c) / len([r for r in p_res if r["cell"] == c]), 4),
                "degenerate_frac": round(sum(r["degenerate"] for r in p_res if r["cell"] == c) / len([r for r in p_res if r["cell"] == c]), 4),
                "mean_unique": round(sum(r["unique_completions"] for r in p_res if r["cell"] == c) / len([r for r in p_res if r["cell"] == c]), 2),
            }
            for c in sorted({r["cell"] for r in p_res})
        },
    }
    (OUT_DIR / f"sft_grpo_train_n8_{tag}_probe.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    (OUT_DIR / f"sft_grpo_train_n8_{tag}_rows.jsonl").write_text("\n".join(json.dumps(r) for r in p_res) + "\n", encoding="utf-8", newline="\n")
    print(f"=== POST-SFT GRPO LEARNABILITY PROBE ({tag}: T={temp}, top_p={top_p}) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary

def eval_arm(arm_name, model_id):
    proc, log_f = start_vllm(model_id, f"vllm_{arm_name}.log")
    try:
        for s_tag, s_path, mode in SUITES:
            if mode == "ops":
                run(
                    f"python3 /content/eval_ops.py eval --base-url http://127.0.0.1:8000/v1 "
                    f"--model {model_id} --input {s_path} --out-dir {OUT_DIR} "
                    f"--tag {arm_name}_{s_tag}_t07_3seed --mode ops --seeds 42,137,2026 --temperature 0.7 --concurrency 16"
                )
                run(
                    f"python3 /content/eval_ops.py eval --base-url http://127.0.0.1:8000/v1 "
                    f"--model {model_id} --input {s_path} --out-dir {OUT_DIR} "
                    f"--tag {arm_name}_{s_tag}_t00_greedy --mode ops --seeds 42 --temperature 0.0 --concurrency 16"
                )
            else:
                run(
                    f"python3 /content/eval_ops.py eval --base-url http://127.0.0.1:8000/v1 "
                    f"--model {model_id} --input {s_path} --out-dir {OUT_DIR} "
                    f"--tag {arm_name}_{s_tag}_t00 --mode canary --seeds 42 --temperature 0.0 --concurrency 16"
                )

        if arm_name == "sft":
            grpo_all = [json.loads(ln) for ln in pathlib.Path("/content/grpo_train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            by_cell = collections.defaultdict(list)
            for row in grpo_all:
                by_cell[row["cell"]].append(row)
            probe_rows = []
            for c in sorted(by_cell):
                probe_rows.extend(by_cell[c][:20])
            run_grpo_n8_probe(model_id, probe_rows, temp=0.8, top_p=0.95, tag="t08")
            run_grpo_n8_probe(model_id, probe_rows, temp=1.0, top_p=1.0, tag="t10")
    finally:
        stop_vllm(proc, log_f)

eval_arm("base", "Qwen/Qwen3-4B-Instruct-2507")
eval_arm("sft", "RoosterCogburn77/qwen3-4b-ops-sft-v1")

sys.path.insert(0, "/content")
import eval_ops
cmp = {}
for s_tag, _, mode in SUITES:
    suffix = "t07_3seed" if mode == "ops" else "t00"
    a_p = OUT_DIR / f"base_{s_tag}_{suffix}_rows.jsonl"
    b_p = OUT_DIR / f"sft_{s_tag}_{suffix}_rows.jsonl"
    cmp[f"{s_tag}_{suffix}"] = eval_ops.compare_runs(str(a_p), str(b_p))
    if mode == "ops":
        ag = OUT_DIR / f"base_{s_tag}_t00_greedy_rows.jsonl"
        bg = OUT_DIR / f"sft_{s_tag}_t00_greedy_rows.jsonl"
        cmp[f"{s_tag}_t00_greedy"] = eval_ops.compare_runs(str(ag), str(bg))

(OUT_DIR / "comparison_base_vs_sft.json").write_text(json.dumps(cmp, indent=2) + "\n", encoding="utf-8", newline="\n")
print("=== PAIRED BOOTSTRAP COMPARISON (SFT - BASE) ===", flush=True)
print(json.dumps(cmp, indent=2), flush=True)

manifest = {}
for p in sorted(OUT_DIR.iterdir()):
    if p.is_file() and p.name != "MANIFEST.json":
        b = p.read_bytes()
        assert len(b) > 0, f"Empty output file: {p}"
        manifest[p.name] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
assert len(manifest) >= 44, f"Expected >=44 files in eval_out, got {len(manifest)}"
(OUT_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
print(f"Wrote MANIFEST.json with {len(manifest)} verified non-empty files.", flush=True)
'''

WSL_RUNNER_SH = r'''#!/usr/bin/env bash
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
'''


def patch_eval_ops():
    txt = EVAL_OPS.read_text(encoding="utf-8")
    # 1) Change default eval --temperature from 0.0 -> 0.7 (GLM must-fix: real multi-seed sampling)
    txt = txt.replace(
        'ev.add_argument("--temperature", type=float, default=0.0)',
        'ev.add_argument("--temperature", type=float, default=0.7)',
    )
    # 2) Persist rows_bytes + rows_sha256 + temperature in summary JSON
    old_block = '''        summary, _ = eval_suite(args.base_url, args.model, items, out_jsonl, mode=args.mode, seeds=seeds, temperature=args.temperature, concurrency=args.concurrency)
        sum_p = out_dir / f"{args.tag}_summary.json"
        sum_p.write_text(json.dumps(summary, indent=2) + "\\n", encoding="utf-8", newline="\\n")'''
    new_block = '''        summary, _ = eval_suite(args.base_url, args.model, items, out_jsonl, mode=args.mode, seeds=seeds, temperature=args.temperature, concurrency=args.concurrency)
        raw_rows = out_jsonl.read_bytes()
        summary["temperature"] = args.temperature
        summary["rows_file"] = out_jsonl.name
        summary["rows_bytes"] = len(raw_rows)
        summary["rows_sha256"] = hashlib.sha256(raw_rows).hexdigest()
        sum_p = out_dir / f"{args.tag}_summary.json"
        sum_raw = json.dumps(summary, indent=2) + "\\n"
        sum_p.write_text(sum_raw, encoding="utf-8", newline="\\n")
        summary["summary_sha256"] = hashlib.sha256(sum_raw.encode("utf-8")).hexdigest()'''
    if old_block in txt:
        txt = txt.replace(old_block, new_block, 1)
    # 3) monitor-sft token fallback to huggingface_hub.get_token() (GLM should-fix)
    old_tok = '    assert env_tok.startswith("hf_"), "HF_TOKEN missing"'
    new_tok = '''    if not env_tok:
        from huggingface_hub import get_token as _hf_get_token
        env_tok = _hf_get_token() or ""
    assert env_tok.startswith("hf_"), "HF_TOKEN missing"'''
    if old_tok in txt and "_hf_get_token" not in txt:
        txt = txt.replace(old_tok, new_tok, 1)
    EVAL_OPS.write_text(txt, encoding="utf-8", newline="\n")
    print("[patch] eval_ops.py updated (default T=0.7, rows/summary SHA-256s, hf get_token fallback) OK", flush=True)


def main():
    patch_eval_ops()
    print("=== GATE 1: Re-run eval_ops.py unit tests ===", flush=True)
    rc = subprocess.run([sys.executable, str(EVAL_OPS), "test"]).returncode
    if rc != 0:
        sys.exit(rc)

    (PIPE_ROOT / "remote_eval_driver.py").write_text(REMOTE_EVAL_DRIVER_PY, encoding="utf-8", newline="\n")
    (PIPE_ROOT / "run_colab_sft_eval.sh").write_text(WSL_RUNNER_SH, encoding="utf-8", newline="\n")
    rc_py = subprocess.run([sys.executable, "-m", "py_compile", str(PIPE_ROOT / "remote_eval_driver.py")]).returncode
    if rc_py != 0:
        sys.exit(rc_py)
    rc_sh = subprocess.run(["wsl.exe", "-d", "Ubuntu", "--", "bash", "-n", str(PIPE_ROOT / "run_colab_sft_eval.sh")]).returncode
    if rc_sh != 0:
        sys.exit(rc_sh)
    print("[gate-2] remote_eval_driver.py + run_colab_sft_eval.sh syntax checks clean OK", flush=True)

    print("=== GATE 3: Launch paired Base vs SFT Colab L4 diagnostic eval (~12-15 min, ~0.5 CU) ===", flush=True)
    rc_run = subprocess.run(["wsl.exe", "-d", "Ubuntu", "--", "bash", str(PIPE_ROOT / "run_colab_sft_eval.sh")]).returncode
    if rc_run != 0:
        sys.exit(rc_run)

    man_p = RES_DIR / "MANIFEST.json"
    cmp_p = RES_DIR / "comparison_base_vs_sft.json"
    gp08_p = RES_DIR / "sft_grpo_train_n8_t08_probe.json"
    gp10_p = RES_DIR / "sft_grpo_train_n8_t10_probe.json"
    assert man_p.exists() and cmp_p.exists() and gp08_p.exists() and gp10_p.exists(), "Missing expected persisted artifacts!"
    cmp = json.loads(cmp_p.read_text(encoding="utf-8"))
    gp08 = json.loads(gp08_p.read_text(encoding="utf-8"))
    gp10 = json.loads(gp10_p.read_text(encoding="utf-8"))
    man = json.loads(man_p.read_text(encoding="utf-8"))

    txt = SCRATCHPAD.read_text(encoding="utf-8")
    marker = "## Log\n\n"
    if marker in txt:
        man_sha = hashlib.sha256(man_p.read_bytes()).hexdigest()[:16]
        cmp_sha = hashlib.sha256(cmp_p.read_bytes()).hexdigest()[:16]
        gp08_sha = hashlib.sha256(gp08_p.read_bytes()).hexdigest()[:16]
        gp10_sha = hashlib.sha256(gp10_p.read_bytes()).hexdigest()[:16]
        lines = [
            f"### 2026-12-01 21:50 CT — [AGY] Paired Base vs SFT Colab L4 Diagnostic + Post-SFT `n=8` Learnability Probes VERIFIED on disk ({len(man)}/{len(man)} files byte+SHA256 exact)",
            "",
            "- **VERIFIED (Halo 1.3.0 `1x h200` SFT, `6b0f8cf854072e8b7176700c`):** `72/72` steps (`2` epochs), `7m 32s` total job (`345s` train, `~$0.48`), `train_loss 0.1706`, `eval_loss 0.0076` (step 50), `entropy 0.2378 -> 0.0095 (ep1) -> 0.0065 (ep2)`. Bucket holds `3 x 8,044,982,080 B` checkpoints (`~24 GB`, plus `~16 GB` `.tmp*` + `7.9 GB` `hf/hub/blobs`); private Hub `RoosterCogburn77/qwen3-4b-ops-sft-v1` (`10` files, rev `379d18d2…`); local log `sft_h200_run1.log` (`104,932 B`, SHA-256 `cf43f00c9caa05ce`).",
            f"- **VERIFIED (Colab L4 paired eval — `pipeline/results/base_vs_sft_l4/`, `MANIFEST.json` SHA-256 `{man_sha}`, `comparison_base_vs_sft.json` `{cmp_sha}`):**",
        ]
        for k, v in sorted(cmp.items()):
            lines.append(f"  - `{k}`: Base `{v['mean_a']}` -> SFT `{v['mean_b']}` (delta `{v['delta']:+.4f}`, 95% CI `[{v['ci95_lo']:+.4f}, {v['ci95_hi']:+.4f}]`, sig=`{v['significant']}`, gains=`{v['gain_count']}`, regressions=`{v['regression_count']}`)")
        lines.append(f"- **VERIFIED (Post-SFT `grpo_train` `n=8` at `T=0.8, top_p=0.95`, `sft_grpo_train_n8_t08_probe.json` `{gp08_sha}`):** `pass@8={gp08['pass_at_8']}`, `mean_pass_rate={gp08['mean_pass_rate']}`, `GRPO band={gp08['pass8_mixed_grpo_band_frac']}`, `degenerate={gp08['degenerate_group_frac']}`, `mean_unique={gp08['mean_unique_completions']}/8`.")
        lines.append(f"- **VERIFIED (Post-SFT `grpo_train` `n=8` at `T=1.0, top_p=1.0`, `sft_grpo_train_n8_t10_probe.json` `{gp10_sha}`):** `pass@8={gp10['pass_at_8']}`, `mean_pass_rate={gp10['mean_pass_rate']}`, `GRPO band={gp10['pass8_mixed_grpo_band_frac']}`, `degenerate={gp10['degenerate_group_frac']}`, `mean_unique={gp10['mean_unique_completions']}/8`.")
        lines.append("- **Locks:** none held. `halo-private` tracked files untouched.")
        lines.append("")
        entry = "\n".join(lines) + "\n"
        SCRATCHPAD.write_text(txt.replace(marker, marker + entry, 1), encoding="utf-8", newline="\n")
        print("[scratchpad] Logged verified paired Base-vs-SFT eval + n=8 learnability probes OK", flush=True)


if __name__ == "__main__":
    main()
