import os, subprocess, sys, time, urllib.request

def run(cmd):
    print(f"+ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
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
    while time.time() - t0 < 600:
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
    run("python3 /content/ops_probe.py eval --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507 --input /content/probe_120.jsonl --out-dir /content/out --seed 42 --n-samples 8 --concurrency 16")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
    log_f.close()
