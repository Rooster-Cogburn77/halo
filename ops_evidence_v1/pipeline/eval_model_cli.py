#!/usr/bin/env python3
"""Container-portable multi-arm & judge-facing evaluation CLI for ops_evidence_v1.

Two modes:
  1. HF Jobs driver on the vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0): --arm NAME=MODEL per
     checkpoint; vLLM is spawned per arm under --served-model-name NAME with explicit sampling (--top-k 20 sampled,
     -1 at T=0), paired bootstrap comparisons, byte+SHA-256 MANIFEST.json, and os.sync + a settle window before exit
     so a bucket mount commits. The trainer image (halo:hopper-1.3.0) has no vLLM; this mode fails loud there.
  2. Judge-facing finetune.eval_command: a separate script against an EXTERNAL OpenAI-compatible endpoint on the same
     network (organizer ruling, Discord apsys 2026-12-01): --base-url http://<host>:<port>/v1 --arm NAME=<served model id>.
     stdlib + eval_ops only; no token, nothing installed. Who serves the models is documented in SUBMISSION.md.

Output filenames state what ran: <arm>_<suite>_t<temp>_<n>seed (t07_3seed, t10_2seed), t00_greedy for one seed at T=0.
"""
import argparse, collections, concurrent.futures, hashlib, importlib.util, json, os, pathlib, shutil, socket, statistics, subprocess, sys, tempfile, time, urllib.request
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PIPE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(PIPE))
import eval_ops

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
ALL_SUITES = [
    ("id120", "eval_id_120.jsonl", "ops"),
    ("ood120", "eval_ood_120.jsonl", "ops"),
    ("real30", "eval_real_wsl_30.jsonl", "ops"),
    ("cf40", "eval_counterfactual_40pairs.jsonl", "ops"),
    ("pert60", "eval_perturbed_60.jsonl", "ops"),
    ("canary100", "eval_canary_100.jsonl", "canary"),
]
# Row counts every copy of a suite must have; a truncated or partial download stops the run before any item is scored.
EXPECTED_ROWS = {"id120": 120, "ood120": 120, "real30": 30, "cf40": 80, "pert60": 60, "canary100": 100, "grpo_train_v2.jsonl": 600}


def fetch_public(url, dest, timeout=120):
    """Anonymous GET with the stdlib only. The judges' rerun of finetune.eval_command has no token and installs
    nothing (competition/submission.yaml), so the eval data must be reachable without either."""
    req = urllib.request.Request(url, headers={"User-Agent": "ops-evidence-v1-eval"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)
    return dest


def resolve_data(data_dir_arg, data_url, data_sha256, needed):
    """Local files when --data-dir holds all needed files (and --data-url wasn't requested without --data-dir);
    otherwise fetch every needed file anonymously from --data-url (e.g. https://huggingface.co/datasets/<u/r>/resolve/main/).
    With --data-sha256 (accepts both {file: {"sha256": ...}} and {file: "..."}), every file must match before scoring."""
    if data_url and data_dir_arg is None:
        local = None
    else:
        local = pathlib.Path(data_dir_arg) if data_dir_arg is not None else (PIPE / "data")
    if local is not None and local.is_dir():
        missing = [f for f in needed if not (local / f).is_file()]
        if not missing:
            return local, "local"
        if not data_url:
            assert not missing, f"--data-dir {local} lacks {missing}"
    assert data_url, f"--data-dir {local} does not exist and no --data-url was given"
    base = data_url.rstrip("/") + "/"
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="ops-eval-data-"))
    hashes = json.loads(pathlib.Path(fetch_public(data_sha256, tmp / "sha256.json")).read_text(encoding="utf-8")) if data_sha256 else None
    for f in needed:
        p = fetch_public(base + f, tmp / f)
        if hashes is not None:
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            entry = hashes.get(f)
            exp = entry.get("sha256") if isinstance(entry, dict) else entry
            assert isinstance(exp, str) and got == exp, f"{f}: sha256 {got[:16]} != published {str(exp)[:16]} -- refusing to score"
    print(f"[data] fetched {len(needed)} files anonymously from {base} "
          + ("and verified each against the published sha256" if hashes is not None else "(no --data-sha256: content unverified)")
          + f" -> {tmp}", flush=True)
    return tmp, "fetched"


def is_local_path(model_spec):
    """A filesystem path (absolute, drive letter, ./ ../ , any backslash, two or more slashes, or one that exists on
    disk) rather than a Hub id (exactly ns/name)."""
    s = str(model_spec)
    return (s.startswith(("/", "./", "../", "\\")) or "\\" in s or s.count("/") >= 2 or (len(s) > 1 and s[1] == ":")
            or pathlib.Path(s).exists())


def preflight_arms(arms):
    """Before any vLLM start: a local arm needs config.json, tokenizer.json and at least one safetensors shard."""
    for name, mpath in arms:
        if is_local_path(mpath):
            p = pathlib.Path(mpath)
            assert (p / "config.json").is_file(), f"{name}: config.json missing in {p}"
            assert (p / "tokenizer.json").is_file(), f"{name}: tokenizer.json missing in {p}"
            assert sorted(p.glob("model*.safetensors")), f"{name}: no model.safetensors / model-0000X-of-0000Y.safetensors in {p}"


def _log_tail(path, n=40):
    try:
        return "".join(pathlib.Path(path).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)[-n:])
    except Exception as e:
        return f"<no log tail: {e}>"


def _wait_port_free(port, timeout_s):
    """True once the port can be bound again, which is what the next vLLM needs. A connect probe is not enough: a
    listener whose backlog is full refuses or times out a second connect and reads as free (measured on Windows:
    connect_ex 0, then 10061/10035 against the same live listener; bind-probe 10048 while held, success once freed).
    SO_REUSEADDR on Unix ignores TIME_WAIT sockets, as uvicorn does; on Windows it would let the probe bind beside a
    live listener, so it is not set there."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if sys.platform != "win32":
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return True
            except OSError:
                pass
        time.sleep(1.0)
    return False


def _terminate(proc):
    """terminate, wait up to 20 s, then kill and wait: never leave an engine process behind on any exit path."""
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except Exception:
        proc.kill()
        proc.wait(timeout=10)


def start_vllm(model_path, served_name, log_path, port):
    vllm_bin = shutil.which("vllm")
    if not vllm_bin and importlib.util.find_spec("vllm") is None:
        raise RuntimeError(f"vLLM is neither on PATH nor importable: the spawn mode needs the vLLM image ({VLLM_IMAGE}); "
                           "halo:hopper-1.3.0 has no vLLM. The judge-facing mode is --base-url against an external endpoint.")
    cmd = ([vllm_bin, "serve", model_path] if vllm_bin
           else [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model_path])
    cmd += [
        "--served-model-name", served_name, "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--max-model-len", "8192", "--gpu-memory-utilization", "0.85",
        "--enable-prefix-caching", "--generation-config", "vllm",
    ]
    if is_local_path(model_path):
        cmd += ["--tokenizer", model_path]
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 600:
        if proc.poll() is not None:
            log_f.flush()
            log_f.close()
            raise RuntimeError(f"vLLM exited rc={proc.returncode} for {served_name}; log tail:\n{_log_tail(log_path)}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                if r.status == 200:
                    return proc, log_f
        except Exception:
            time.sleep(3)
    _terminate(proc)
    log_f.flush()
    log_f.close()
    raise TimeoutError(f"vLLM readiness timeout for {served_name}; log tail:\n{_log_tail(log_path)}")


def stop_vllm(proc, log_f, port):
    _terminate(proc)
    log_f.close()
    if not _wait_port_free(port, 60.0):
        print(f"[vllm] WARNING: port {port} still bound 60 s after pid {proc.pid} exited; the next arm may fail to bind",
              file=sys.stderr, flush=True)


def run_suffix(temp, n_seeds):
    """The file suffix states what ran: t07_3seed, t10_2seed, t00_greedy (one seed at T=0), t00_2seed."""
    t = int(round(float(temp) * 10))
    return f"t{t:02d}_greedy" if (float(temp) == 0.0 and n_seeds == 1) else f"t{t:02d}_{n_seeds}seed"


def planned_runs(mode, seeds, temperature, skip_greedy):
    runs = []
    if mode == "ops":
        runs.append((run_suffix(temperature, len(seeds)), seeds, float(temperature)))
        if not skip_greedy:
            runs.append((run_suffix(0.0, 1), (seeds[0],), 0.0))
    else:
        runs.append((run_suffix(0.0, 1), (seeds[0],), 0.0))
    return runs


def run_probe_n8(base_url, served_name, data_dir, out_dir, arm_name, temp=1.0, top_p=1.0, top_k=-1):
    """n=8 learnability probe on grpo_train_v2, 20 prompts per cell. Every Dec 1 probe of this kind ran at an
    effective top_k=20 (generation_config); this one puts top_k in its filename and summary, and keeps every
    completion in a rows file so the result can be audited."""
    rows = [json.loads(l) for l in (data_dir / "grpo_train_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_c = collections.defaultdict(list)
    for r in rows:
        by_c[r["cell"]].append(r)
    probe_rows = [r for c in sorted(by_c) for r in by_c[c][:20]]

    def one(row):
        body = {"model": served_name, "messages": row["prompt"], "temperature": temp, "top_p": top_p, "top_k": top_k,
                "n": 8, "max_tokens": 448, "seed": 42}
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            choices = [c["message"]["content"] for c in json.loads(r.read().decode("utf-8"))["choices"]]
        gt = row["answer"].strip()
        accs = [1.0 if (eval_ops.extract_last_boxed(c) or "").strip() == gt else 0.0 for c in choices]
        return {"id": row["id"], "cell": row["cell"], "style": row.get("style"), "n": len(choices), "accs": accs,
                "pass_at_8": any(a == 1.0 for a in accs),
                "pass_rate": round(sum(accs) / len(accs), 4) if accs else 0.0,
                "unique": len(set(choices)),
                "degenerate": (statistics.pstdev(accs) == 0.0) if accs else True,
                "completions": choices}

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        res = list(ex.map(one, probe_rows))

    def agg(rs):
        k = len(rs)
        return {"n": k,
                "pass_at_8": round(sum(r["pass_at_8"] for r in rs) / k, 4),
                "mean_pass_rate": round(sum(r["pass_rate"] for r in rs) / k, 4),
                "grpo_band_frac": round(sum(0.0 < r["pass_rate"] < 1.0 for r in rs) / k, 4),
                "degenerate_frac": round(sum(r["degenerate"] for r in rs) / k, 4),
                "mean_unique": round(sum(r["unique"] for r in rs) / k, 2)}

    tk = "off" if top_k <= 0 else str(top_k)
    stem = f"{arm_name}_grpo_n8_g2_t10_topk{tk}"
    rows_p = out_dir / f"{stem}_rows.jsonl"
    with rows_p.open("w", encoding="utf-8", newline="\n") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    overall = agg(res)
    s = {"arm": arm_name, "n_prompts": len(res), "temperature": temp, "top_p": top_p, "top_k": top_k, "rows_file": rows_p.name,
         **overall, "by_cell": {c: agg([r for r in res if r["cell"] == c]) for c in sorted(by_c)}}
    (out_dir / f"{stem}_probe.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8", newline="\n")
    return s


def _sync():
    try:
        os.sync()
    except Exception:  # not available on every platform; a no-op there
        pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="NAME=MODEL_ID_OR_PATH (repeatable)")
    ap.add_argument("--data-dir", default=None, help="local data dir (default: <script>/data when --data-url is absent)")
    ap.add_argument("--data-url", default=None, help="public base URL to fetch the suite files from when --data-dir is absent (anonymous HTTPS)")
    ap.add_argument("--data-sha256", default=None, help="URL of a published {file: sha256} JSON; every fetched file must match")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-url", default=None, help="Existing OpenAI-compatible /v1 URL (skips vLLM spawn)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--seeds", default="42,137,2026")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--suites", default="id120,ood120,real30,cf40,pert60,canary100")
    ap.add_argument("--skip-greedy", action="store_true")
    ap.add_argument("--probe-g2", action="store_true")
    ap.add_argument("--compare-against", default=None, help="an --arm name; every other arm is compared against it")
    ap.add_argument("--settle-s", type=int, default=30, help="os.sync, sleep, os.sync before exit so a bucket mount commits")
    args = ap.parse_args(argv)

    arms = [tuple(a.split("=", 1)) for a in args.arm]
    assert all(len(a) == 2 and a[0] and a[1] for a in arms), f"bad --arm specs: {args.arm}"
    assert len({a for a, _ in arms}) == len(arms), f"duplicate arm names: {arms}"
    if args.compare_against and args.compare_against not in [a for a, _ in arms]:
        ap.error(f"--compare-against {args.compare_against!r} is not an --arm name {[a for a, _ in arms]}")
    if not args.base_url:
        preflight_arms(arms)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    assert seeds, "--seeds must name at least one seed"
    want = set(s.strip() for s in args.suites.split(",") if s.strip())
    suites = [s for s in ALL_SUITES if s[0] in want]
    assert suites, f"no suites matched {want}"
    need = [fn for _, fn, _ in suites] + (["grpo_train_v2.jsonl"] if args.probe_g2 else [])
    data_dir, source = resolve_data(args.data_dir, args.data_url, args.data_sha256, need)
    print(f"[data] source: {source} ({data_dir})", flush=True)

    all_summaries = {}
    for arm_name, model_path in arms:
        proc, log_f = None, None
        base_url = args.base_url or f"http://127.0.0.1:{args.port}/v1"
        served = arm_name if not args.base_url else model_path
        if args.base_url and model_path == "auto":
            # Judge contract: the rerun need not know what name the endpoint serves; ask the endpoint.
            served = eval_ops.detect_model(base_url)
            print(f"[arm] {arm_name}: served model id resolved from {base_url}/models -> {served}", flush=True)
        if not args.base_url:
            proc, log_f = start_vllm(model_path, arm_name, out_dir / f"vllm_{arm_name}.log", args.port)
        try:
            arm_sum = {}
            for tag, fn, mode in suites:
                items = [json.loads(l) for l in (data_dir / fn).read_text(encoding="utf-8").splitlines() if l.strip()]
                assert len(items) == EXPECTED_ROWS[tag], f"{fn}: {len(items)} items, expected {EXPECTED_ROWS[tag]} -- a partial or wrong-version suite; refusing to score"
                for suf, r_seeds, temp in planned_runs(mode, seeds, args.temperature, args.skip_greedy):
                    r_p = out_dir / f"{arm_name}_{tag}_{suf}_rows.jsonl"
                    s, _ = eval_ops.eval_suite(base_url, served, items, r_p, mode=mode, seeds=r_seeds, temperature=temp,
                                               concurrency=args.concurrency, top_k=args.top_k)
                    s["rows_file"] = r_p.name
                    s["rows_bytes"] = r_p.stat().st_size
                    s["rows_sha256"] = hashlib.sha256(r_p.read_bytes()).hexdigest()
                    (out_dir / f"{arm_name}_{tag}_{suf}_summary.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8", newline="\n")
                    arm_sum[f"{tag}_{suf}"] = s
            if args.probe_g2:
                arm_sum["probe_g2_t10"] = run_probe_n8(base_url, served, data_dir, out_dir, arm_name)
            all_summaries[arm_name] = arm_sum
        finally:
            if proc is not None:
                stop_vllm(proc, log_f, args.port)

    comparisons = {}
    if args.compare_against:
        ref = args.compare_against
        for arm_name, _ in arms:
            if arm_name == ref:
                continue
            cmp = {}
            for tag, _, mode in suites:
                for suf, _, _ in planned_runs(mode, seeds, args.temperature, args.skip_greedy):
                    cmp[f"{tag}_{suf}"] = eval_ops.compare_runs(str(out_dir / f"{ref}_{tag}_{suf}_rows.jsonl"),
                                                                str(out_dir / f"{arm_name}_{tag}_{suf}_rows.jsonl"))
            (out_dir / f"comparison_{ref}_vs_{arm_name}.json").write_text(json.dumps(cmp, indent=2) + "\n", encoding="utf-8", newline="\n")
            comparisons[f"{ref}_vs_{arm_name}"] = cmp

    summary_doc = {"arms": all_summaries, "comparisons": comparisons,
                   "conditions": {"seeds": list(seeds), "temperature": args.temperature, "top_k": args.top_k, "skip_greedy": args.skip_greedy,
                                  "suites": [s[0] for s in suites], "base_url": bool(args.base_url)}}
    (out_dir / "SUMMARY.json").write_text(json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    manifest = {}
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name != "MANIFEST.json" and p.suffix != ".log":   # a live server log keeps growing after hashing (job 6b10aceb: +3,758 B after the seal)
            b = p.read_bytes()
            assert len(b) > 0, f"empty output: {p}"
            manifest[p.name] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"n_manifest_files": len(manifest), "arms": list(all_summaries)}), flush=True)
    # A bucket mount commits asynchronously (the Dec 1 silent-loss and the smoke checkpoint-25 both died without this).
    _sync()
    if args.settle_s > 0:
        print(f"[settle] os.sync(); {args.settle_s}s; os.sync() before exit", flush=True)
        time.sleep(args.settle_s)
        _sync()
    return 0


if __name__ == "__main__":
    sys.exit(main())
