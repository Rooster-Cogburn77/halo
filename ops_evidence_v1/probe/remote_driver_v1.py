import json, os, subprocess, sys, time, urllib.request

# remote_driver_v1.py — runs INSIDE the Colab VM via `colab exec -f`.
# Fixed 2026-12-01 (GLM audit): writes /content/out/MANIFEST.json (name -> bytes) after the evals and
# fails loudly if any expected result file is missing or empty, before vLLM is torn down.
EXPECTED = [
    "v1_verdict_first_summary.json", "v1_verdict_first_greedy.jsonl", "v1_verdict_first_n8.jsonl",
    "v1_analysis_first_summary.json", "v1_analysis_first_greedy.jsonl", "v1_analysis_first_n8.jsonl",
    "real_wsl_30_summary.json", "real_wsl_30_greedy.jsonl", "real_wsl_30_n8.jsonl",
]
OUT = "/content/out"


def run(cmd):
    print(f"+ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for ln in p.stdout:
        print(ln, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"cmd failed rc={rc}: {cmd}")


def write_manifest():
    os.makedirs(OUT, exist_ok=True)
    files = {}
    for name in sorted(os.listdir(OUT)):
        path = os.path.join(OUT, name)
        files[name] = os.path.getsize(path) if os.path.isfile(path) else -1
    with open(os.path.join(OUT, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump({"out": OUT, "files": files, "expected": EXPECTED}, f, indent=2)
    print("[manifest] /content/out:", json.dumps(files), flush=True)
    missing = [fn for fn in EXPECTED if files.get(fn, -1) <= 0]
    if missing:
        raise RuntimeError(f"results missing or empty after eval: {missing}")
    print(f"[manifest] all {len(EXPECTED)} expected result files present and non-empty", flush=True)


run("python3 --version && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")
if not os.path.exists("/tmp/vllm-venv/bin/vllm"):
    run("which uv || pip install -q uv")
    run("uv venv /tmp/vllm-venv")
    run("uv pip install --python /tmp/vllm-venv/bin/python vllm")

log_f = open("/content/vllm.log", "w")
cmd = [
    "/tmp/vllm-venv/bin/vllm", "serve", "Qwen/Qwen3-4B-Instruct-2507",
    "--host", "127.0.0.1", "--port", "8000",
    "--dtype", "bfloat16", "--max-model-len", "8192",
    "--gpu-memory-utilization", "0.88", "--enable-prefix-caching",
]
print("Starting vLLM server...", flush=True)
proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
try:
    t0 = time.time()
    ready = False
    while time.time() - t0 < 900:
        if proc.poll() is not None:
            log_f.flush()
            tail = open("/content/vllm.log").read()[-3000:]
            raise RuntimeError(f"vLLM exited early rc={proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3) as r:
                if r.status == 200:
                    print("vLLM READY:", r.read().decode(), flush=True)
                    ready = True
                    break
        except Exception:
            if int(time.time() - t0) % 30 < 5:
                print(f"[wait] vLLM starting ({int(time.time()-t0)}s)...", flush=True)
            time.sleep(5)
    if not ready:
        raise RuntimeError("vLLM readiness timeout")

    # 1) Schema A: verdict_first on v1 hardened 120
    run("python3 /content/ops_probe_v1.py eval --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507 --input /content/probe_v1_120.jsonl --out-dir /content/out --tag v1_verdict_first --schema verdict_first --seed 42 --n-samples 8 --concurrency 16")
    # 2) Schema B: analysis_first on v1 hardened 120
    run("python3 /content/ops_probe_v1.py eval --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507 --input /content/probe_v1_120.jsonl --out-dir /content/out --tag v1_analysis_first --schema analysis_first --seed 42 --n-samples 8 --concurrency 16")
    # 3) Real WSL service-harness 30 captures (analysis_first)
    run("python3 /content/ops_probe_v1.py eval --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507 --input /content/real_wsl_30.jsonl --out-dir /content/out --tag real_wsl_30 --schema analysis_first --seed 42 --n-samples 8 --concurrency 16")
    # 4) Manifest + hard check that every result file exists before teardown.
    write_manifest()
finally:
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
    log_f.close()
