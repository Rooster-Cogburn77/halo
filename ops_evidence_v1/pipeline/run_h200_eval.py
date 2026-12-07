import hashlib, json, os, pathlib, re, shutil, subprocess, sys, time

PIPE = pathlib.Path(__file__).resolve().parent
RES = PIPE / "results" / "base_vs_sft_h200"
SCRATCH = PIPE.parent / "TEAM_SCRATCHPAD.md"
HF_EXE = os.environ.get("HF_EXE", "hf")
ENV_FILE = pathlib.Path(os.environ.get("HALO_ENV") or (pathlib.Path(__file__).resolve().parents[2] / ".env"))
BUCKET = "hf://buckets/RoosterCogburn77/halo-runs"

DRIVER = r"""import collections, concurrent.futures, hashlib, json, os, pathlib, shutil, statistics, subprocess, sys, time, urllib.request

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
"""

def load_hf_token():
    tok = os.environ.get("HF_TOKEN", "")
    if not tok and ENV_FILE.exists():
        for ln in ENV_FILE.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln.startswith("HF_TOKEN="):
                tok = ln.split("=", 1)[1].strip().strip('"').strip("'")
                break
    if not tok:
        from huggingface_hub import get_token
        tok = get_token() or ""
    assert tok.startswith("hf_"), "HF_TOKEN missing"
    return tok

def main():
    print("=== 0. Verify 0 active Colab sessions ===", flush=True)
    subprocess.run(["wsl.exe", "-d", "Ubuntu", "--", "bash", "-lc", "export PATH=$HOME/.local/bin:$PATH; colab sessions || true; colab usage || true"], check=False)

    drv = PIPE / "h200_eval_driver.py"
    drv.write_text(DRIVER, encoding="utf-8", newline="\n")
    subprocess.run([sys.executable, "-m", "py_compile", str(drv)], check=True)
    print(f"[ok] wrote & compiled {drv}", flush=True)

    tok = load_hf_token()
    env = os.environ.copy()
    env["HF_TOKEN"] = tok

    print("=== 1. Submit HF Jobs 1x h200 paired eval (Base + SFT-ep1 + SFT-ep2) ===", flush=True)
    cmd = [
        HF_EXE, "jobs", "run", "--detach",
        "--name", "ops-eval-sft-h200",
        "--flavor", "h200",
        "--timeout", "45m",
        "-e", "HF_HOME=/outputs/hf",
        "-v", f"{PIPE}:/pipeline:ro",
        "-v", f"{BUCKET}:/outputs",
        "public.ecr.aws/whitecircle/halo:hopper-1.3.0", "--",
        "python3", "/pipeline/h200_eval_driver.py",
    ]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    print(p.stdout, flush=True)
    if p.stderr:
        print(p.stderr, file=sys.stderr, flush=True)
    if p.returncode != 0:
        sys.exit(p.returncode)

    combined = p.stdout + "\n" + p.stderr
    m = re.search(r"/jobs/[^/\s]+/([0-9a-f]{24})", combined) or re.search(r"\bid\s*[:=]\s*([0-9a-f]{24})", combined)
    assert m, f"Could not parse job_id from output:\n{combined}"
    job_id = m.group(1)
    print(f"[job] submitted job_id={job_id} url=https://huggingface.co/jobs/RoosterCogburn77/{job_id}", flush=True)

    from huggingface_hub import inspect_job, fetch_job_logs, list_bucket_tree, download_bucket_files, delete_bucket_files
    t0 = time.time()
    last_stage = None
    while time.time() - t0 < 2700:
        info = inspect_job(job_id=job_id, token=tok)
        stage = getattr(info.status, "stage", str(info.status))
        if stage != last_stage or int(time.time() - t0) % 60 < 10:
            print(f"[h200-eval] {job_id} stage={stage} elapsed={int(time.time()-t0)}s", flush=True)
            last_stage = stage
        if stage in ("COMPLETED", "ERROR", "CANCELED", "FAILED"):
            break
        time.sleep(10)

    lines = list(fetch_job_logs(job_id=job_id, token=tok))
    log_p = PIPE / "results" / "eval_h200_run1.log"
    log_p.parent.mkdir(parents=True, exist_ok=True)
    log_p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    log_sha = hashlib.sha256(log_p.read_bytes()).hexdigest()
    print(f"[log] saved {log_p} ({log_p.stat().st_size} B, sha256={log_sha[:16]}) stage={stage}", flush=True)
    for ln in lines[-40:]:
        print(ln, flush=True)
    if stage != "COMPLETED":
        sys.exit(1)

    print("=== 2. Download & verify 100% of MANIFEST.json files byte+SHA256 exact ===", flush=True)
    if RES.exists() and any(RES.iterdir()):
        arch = PIPE / "results" / f"base_vs_sft_h200_prev_{time.strftime('%Y%m%d_%H%M%S')}"
        shutil.move(str(RES), str(arch))
        print(f"[archive] moved stale results to {arch}", flush=True)
    RES.mkdir(parents=True, exist_ok=True)

    bucket_id = "RoosterCogburn77/halo-runs"
    prefix = "eval/base_vs_sft_h200"
    tree = list(list_bucket_tree(bucket_id, prefix=prefix, recursive=True, token=tok))
    files = [x.path for x in tree if getattr(x, "type", "") == "file" or not x.path.endswith("/")]
    pairs = [(fp, RES / pathlib.Path(fp).name) for fp in files if fp.startswith(prefix + "/")]
    assert pairs, f"No files found in bucket under {prefix}"
    download_bucket_files(bucket_id, files=pairs, token=tok)

    man_p = RES / "MANIFEST.json"
    assert man_p.exists(), "MANIFEST.json missing after bucket download"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    failed = []
    for name, meta in sorted(man.items()):
        dst = RES / name
        if not dst.exists():
            failed.append(f"{name}: missing")
            continue
        b = dst.read_bytes()
        sha = hashlib.sha256(b).hexdigest()
        if len(b) != meta["bytes"] or sha != meta["sha256"]:
            failed.append(f"{name}: local=({len(b)},{sha[:12]}) != remote=({meta['bytes']},{meta['sha256'][:12]})")
    if failed:
        print("VERIFICATION FAILURES:", failed, file=sys.stderr, flush=True)
        sys.exit(2)
    print(f"ALL {len(man)}/{len(man)} FILES VERIFIED BYTE-EXACT + SHA256-EXACT!", flush=True)

    print("=== 3. Remove leftover .tmp* upload files in bucket (keep hf/hub/blobs cache) ===", flush=True)
    ckpt_tree = list(list_bucket_tree(bucket_id, prefix="checkpoints/sft-qwen3-4b-ops-v1", recursive=True, token=tok))
    tmps = [x.path for x in ckpt_tree if pathlib.Path(x.path).name.startswith(".tmp")]
    if tmps:
        delete_bucket_files(bucket_id, paths=tmps, token=tok)
        print(f"[cleanup] deleted leftover bucket temps: {tmps}", flush=True)
    else:
        print("[cleanup] no .tmp* files found", flush=True)

    # Append concise verified results to TEAM_SCRATCHPAD.md
    ep1_cmp = json.loads((RES / "comparison_base_vs_sft_ep1.json").read_text(encoding="utf-8"))
    ep2_cmp = json.loads((RES / "comparison_base_vs_sft_ep2.json").read_text(encoding="utf-8"))
    p1_08 = json.loads((RES / "sft_ep1_grpo_n8_t08_probe.json").read_text(encoding="utf-8"))
    p1_10 = json.loads((RES / "sft_ep1_grpo_n8_t10_probe.json").read_text(encoding="utf-8"))
    p2_08 = json.loads((RES / "sft_ep2_grpo_n8_t08_probe.json").read_text(encoding="utf-8"))
    p2_10 = json.loads((RES / "sft_ep2_grpo_n8_t10_probe.json").read_text(encoding="utf-8"))
    man_sha = hashlib.sha256(man_p.read_bytes()).hexdigest()[:16]
    entry_lines = [
        f"### 2026-12-01 22:05 CT — [AGY] HF Jobs `1x h200` Paired Base vs SFT-ep1 (`ckpt-36`) vs SFT-ep2 (`ckpt-72`) VERIFIED on disk ({len(man)}/{len(man)} files byte+SHA256 exact)",
        "",
        f"- **VERIFIED (HF Jobs `1x h200` `ops-eval-sft-h200`, job `{job_id}`, `eval_h200_run1.log` `{log_p.stat().st_size} B` SHA-256 `{log_sha[:16]}`, `pipeline/results/base_vs_sft_h200/MANIFEST.json` `{man_sha}`):** zero HF token transferred off HF; bucket `.tmp*` cleaned: `{tmps}`.",
        "- **Base -> SFT-ep1 (`checkpoint-36`):**",
    ]
    for k, v in sorted(ep1_cmp.items()):
        entry_lines.append(f"  - `{k}`: Base `{v['mean_a']}` -> ep1 `{v['mean_b']}` (`{v['delta']:+.4f}`, 95% CI `[{v['ci95_lo']:+.4f}, {v['ci95_hi']:+.4f}]`, sig=`{v['significant']}`, +{v['gain_count']}/-{v['regression_count']})")
    entry_lines.append("- **Base -> SFT-ep2 (`checkpoint-72`):**")
    for k, v in sorted(ep2_cmp.items()):
        entry_lines.append(f"  - `{k}`: Base `{v['mean_a']}` -> ep2 `{v['mean_b']}` (`{v['delta']:+.4f}`, 95% CI `[{v['ci95_lo']:+.4f}, {v['ci95_hi']:+.4f}]`, sig=`{v['significant']}`, +{v['gain_count']}/-{v['regression_count']})")
    entry_lines.append(f"- **Post-SFT `grpo_train` `n=8` learnability probes:**")
    entry_lines.append(f"  - `sft_ep1` `T=0.8`: pass@8 `{p1_08['pass_at_8']}`, mean_pass `{p1_08['mean_pass_rate']}`, GRPO band `{p1_08['pass8_mixed_grpo_band_frac']}`, degen `{p1_08['degenerate_group_frac']}`, uniq `{p1_08['mean_unique_completions']}/8`")
    entry_lines.append(f"  - `sft_ep1` `T=1.0`: pass@8 `{p1_10['pass_at_8']}`, mean_pass `{p1_10['mean_pass_rate']}`, GRPO band `{p1_10['pass8_mixed_grpo_band_frac']}`, degen `{p1_10['degenerate_group_frac']}`, uniq `{p1_10['mean_unique_completions']}/8`")
    entry_lines.append(f"  - `sft_ep2` `T=0.8`: pass@8 `{p2_08['pass_at_8']}`, mean_pass `{p2_08['mean_pass_rate']}`, GRPO band `{p2_08['pass8_mixed_grpo_band_frac']}`, degen `{p2_08['degenerate_group_frac']}`, uniq `{p2_08['mean_unique_completions']}/8`")
    entry_lines.append(f"  - `sft_ep2` `T=1.0`: pass@8 `{p2_10['pass_at_8']}`, mean_pass `{p2_10['mean_pass_rate']}`, GRPO band `{p2_10['pass8_mixed_grpo_band_frac']}`, degen `{p2_10['degenerate_group_frac']}`, uniq `{p2_10['mean_unique_completions']}/8`")
    entry_lines.append("- **Locks:** none held. `halo-private` tracked files untouched.")
    entry_lines.append("")
    txt = SCRATCH.read_text(encoding="utf-8")
    marker = "## Log\n\n"
    if marker in txt:
        SCRATCH.write_text(txt.replace(marker, marker + "\n".join(entry_lines) + "\n", 1), encoding="utf-8", newline="\n")
    print("ALL_DONE_VERIFIED", flush=True)

if __name__ == "__main__":
    main()