import collections, concurrent.futures, hashlib, json, os, pathlib, shutil, statistics, subprocess, sys, time, urllib.request

OUT_DIR = pathlib.Path("/outputs/eval/base_vs_sft_h200")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PIPE_DIR = pathlib.Path("/pipeline")
DATA_DIR = PIPE_DIR / "data"
CKPT_ROOT = "/outputs/checkpoints/sft-qwen3-4b-ops-v1"

def run(cmd):
    print(f"+ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for ln in p.stdout:
        print(ln, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"cmd failed rc={rc}: {cmd}")

run("python3 --version && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")
run(f"ls -lh {CKPT_ROOT} {CKPT_ROOT}/checkpoint-36 {CKPT_ROOT}/checkpoint-72")

def start_vllm(model_path, served_name, log_name, tokenizer_path=None):
    log_p = OUT_DIR / log_name
    log_f = open(log_p, "w")
    vllm_bin = shutil.which("vllm")
    if vllm_bin:
        cmd = [vllm_bin, "serve", model_path]
    else:
        cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model_path]
    cmd += [
        "--served-model-name", served_name,
        "--host", "127.0.0.1", "--port", "8000",
        "--dtype", "bfloat16", "--max-model-len", "8192",
        "--gpu-memory-utilization", "0.85", "--enable-prefix-caching",
    ]
    if tokenizer_path:
        cmd += ["--tokenizer", tokenizer_path]
    print(f"=== Starting vLLM: {served_name} ({model_path}) ===", flush=True)
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 600:
        if proc.poll() is not None:
            log_f.flush()
            tail = log_p.read_text(encoding="utf-8", errors="replace")[-3000:]
            log_f.close()
            raise RuntimeError(f"vLLM exited rc={proc.returncode} for {served_name}:\n{tail}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3) as r:
                if r.status == 200:
                    print(f"vLLM READY ({int(time.time()-t0)}s): {r.read().decode()}", flush=True)
                    return proc, log_f
        except Exception:
            if int(time.time() - t0) % 20 < 4:
                print(f"[wait] vLLM {served_name} starting ({int(time.time()-t0)}s)...", flush=True)
            time.sleep(3)
    proc.terminate()
    log_f.close()
    raise RuntimeError(f"vLLM readiness timeout for {served_name}")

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
    ("id120", str(DATA_DIR / "eval_id_120.jsonl"), "ops"),
    ("ood120", str(DATA_DIR / "eval_ood_120.jsonl"), "ops"),
    ("real30", str(DATA_DIR / "eval_real_wsl_30.jsonl"), "ops"),
    ("cf40", str(DATA_DIR / "eval_counterfactual_40pairs.jsonl"), "ops"),
    ("pert60", str(DATA_DIR / "eval_perturbed_60.jsonl"), "ops"),
    ("canary100", str(DATA_DIR / "eval_canary_100.jsonl"), "canary"),
]

sys.path.insert(0, str(PIPE_DIR))
import eval_ops

def run_grpo_n8_probe(arm_name, served_name, probe_rows, temp, top_p, tag):
    def call_n8(row):
        url = "http://127.0.0.1:8000/v1/chat/completions"
        body = {"model": served_name, "messages": row["prompt"], "temperature": temp, "top_p": top_p, "n": 8, "max_tokens": 448, "seed": 42}
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            choices = [c["message"]["content"] for c in json.loads(r.read().decode("utf-8"))["choices"]]
        gt = row["answer"].strip()
        accs = [1.0 if (eval_ops.extract_last_boxed(c) or "").strip() == gt else 0.0 for c in choices]
        std = statistics.pstdev(accs)
        return {
            "id": row["id"], "cell": row["cell"], "answer": gt,
            "pass_at_8": any(a == 1.0 for a in accs),
            "pass_rate": round(sum(accs)/8.0, 4),
            "std": round(std, 4),
            "unique_completions": len(set(choices)),
            "degenerate": (std == 0.0),
        }
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        p_res = list(ex.map(call_n8, probe_rows))
    n = len(p_res)
    summary = {
        "arm": arm_name, "tag": tag, "n_prompts": n, "n_samples": 8,
        "temperature": temp, "top_p": top_p, "elapsed_sec": round(time.time()-t0, 1),
        "pass_at_8": round(sum(r["pass_at_8"] for r in p_res)/n, 4),
        "mean_pass_rate": round(sum(r["pass_rate"] for r in p_res)/n, 4),
        "mean_unique_completions": round(sum(r["unique_completions"] for r in p_res)/n, 2),
        "pass8_zero_frac": round(sum(r["pass_rate"] == 0.0 for r in p_res)/n, 4),
        "pass8_mixed_grpo_band_frac": round(sum(0.0 < r["pass_rate"] < 1.0 for r in p_res)/n, 4),
        "pass8_all_solved_frac": round(sum(r["pass_rate"] == 1.0 for r in p_res)/n, 4),
        "degenerate_group_frac": round(sum(r["degenerate"] for r in p_res)/n, 4),
        "by_cell": {
            c: {
                "n": len([r for r in p_res if r["cell"] == c]),
                "pass_at_8": round(sum(r["pass_at_8"] for r in p_res if r["cell"] == c)/len([r for r in p_res if r["cell"] == c]), 4),
                "mean_pass_rate": round(sum(r["pass_rate"] for r in p_res if r["cell"] == c)/len([r for r in p_res if r["cell"] == c]), 4),
                "grpo_band_frac": round(sum(0.0 < r["pass_rate"] < 1.0 for r in p_res if r["cell"] == c)/len([r for r in p_res if r["cell"] == c]), 4),
                "degenerate_frac": round(sum(r["degenerate"] for r in p_res if r["cell"] == c)/len([r for r in p_res if r["cell"] == c]), 4),
                "mean_unique": round(sum(r["unique_completions"] for r in p_res if r["cell"] == c)/len([r for r in p_res if r["cell"] == c]), 2),
            }
            for c in sorted({r["cell"] for r in p_res})
        },
    }
    (OUT_DIR / f"{arm_name}_grpo_n8_{tag}_probe.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    (OUT_DIR / f"{arm_name}_grpo_n8_{tag}_rows.jsonl").write_text("\n".join(json.dumps(r) for r in p_res) + "\n", encoding="utf-8", newline="\n")
    print(f"=== GRPO PROBE {arm_name} ({tag}: T={temp}, top_p={top_p}) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

grpo_all = [json.loads(ln) for ln in (DATA_DIR / "grpo_train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
by_cell = collections.defaultdict(list)
for row in grpo_all:
    by_cell[row["cell"]].append(row)
probe_rows = []
for c in sorted(by_cell):
    probe_rows.extend(by_cell[c][:20])

ARMS = [
    ("base", "Qwen/Qwen3-4B-Instruct-2507", None, False),
    ("sft_ep1", f"{CKPT_ROOT}/checkpoint-36", CKPT_ROOT, True),
    ("sft_ep2", f"{CKPT_ROOT}/checkpoint-72", CKPT_ROOT, True),
]

for arm_name, model_path, tok_path, do_probe in ARMS:
    proc, log_f = start_vllm(model_path, arm_name, f"vllm_{arm_name}.log", tokenizer_path=tok_path)
    try:
        for s_tag, s_path, mode in SUITES:
            if mode == "ops":
                run(f"python3 /pipeline/eval_ops.py eval --base-url http://127.0.0.1:8000/v1 --model {arm_name} --input {s_path} --out-dir {OUT_DIR} --tag {arm_name}_{s_tag}_t07_3seed --mode ops --seeds 42,137,2026 --temperature 0.7 --concurrency 32")
                run(f"python3 /pipeline/eval_ops.py eval --base-url http://127.0.0.1:8000/v1 --model {arm_name} --input {s_path} --out-dir {OUT_DIR} --tag {arm_name}_{s_tag}_t00_greedy --mode ops --seeds 42 --temperature 0.0 --concurrency 32")
            else:
                run(f"python3 /pipeline/eval_ops.py eval --base-url http://127.0.0.1:8000/v1 --model {arm_name} --input {s_path} --out-dir {OUT_DIR} --tag {arm_name}_{s_tag}_t00 --mode canary --seeds 42 --temperature 0.0 --concurrency 32")
        if do_probe:
            run_grpo_n8_probe(arm_name, arm_name, probe_rows, 0.8, 0.95, "t08")
            run_grpo_n8_probe(arm_name, arm_name, probe_rows, 1.0, 1.0, "t10")
    finally:
        stop_vllm(proc, log_f)

for a_arm, b_arm, out_name in [
    ("base", "sft_ep1", "comparison_base_vs_sft_ep1.json"),
    ("base", "sft_ep2", "comparison_base_vs_sft_ep2.json"),
    ("sft_ep1", "sft_ep2", "comparison_ep1_vs_ep2.json"),
]:
    cmp = {}
    for s_tag, _, mode in SUITES:
        suf = "t07_3seed" if mode == "ops" else "t00"
        cmp[f"{s_tag}_{suf}"] = eval_ops.compare_runs(str(OUT_DIR / f"{a_arm}_{s_tag}_{suf}_rows.jsonl"), str(OUT_DIR / f"{b_arm}_{s_tag}_{suf}_rows.jsonl"))
        if mode == "ops":
            cmp[f"{s_tag}_t00_greedy"] = eval_ops.compare_runs(str(OUT_DIR / f"{a_arm}_{s_tag}_t00_greedy_rows.jsonl"), str(OUT_DIR / f"{b_arm}_{s_tag}_t00_greedy_rows.jsonl"))
    (OUT_DIR / out_name).write_text(json.dumps(cmp, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"=== {out_name} ===", flush=True)
    for k, v in sorted(cmp.items()):
        print(f"  {k}: {a_arm}={v['mean_a']} -> {b_arm}={v['mean_b']} delta={v['delta']:+.4f} CI=[{v['ci95_lo']:+.4f},{v['ci95_hi']:+.4f}] sig={v['significant']} +{v['gain_count']}/-{v['regression_count']}", flush=True)

manifest = {}
for p in sorted(OUT_DIR.iterdir()):
    if p.is_file() and p.name != "MANIFEST.json":
        b = p.read_bytes()
        assert len(b) > 0, f"Empty output file: {p}"
        manifest[p.name] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
assert len(manifest) >= 70, f"Expected >=70 files in eval_out, got {len(manifest)}"
(OUT_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
run(f"ls -lh {OUT_DIR} && sync")
print(f"H200_EVAL_DONE files={len(manifest)}", flush=True)
