import collections, concurrent.futures, hashlib, json, os, pathlib, statistics, subprocess, sys, time, urllib.request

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
