"""Judge-mode smoke of finetune.eval_command: the conditions the judges create (competition/submission.yaml):
"no tokens and nothing installed (public models and data only)". One job on the cheapest listed GPU type; a vLLM
server in the job serves the checkpoint from the bucket mount; the eval process runs with NO HF_TOKEN in its
environment and fetches the eval data anonymously from the public dataset URL, verifying every file against the
published sha256.json. Default is DRY: it proves the public URL with zero credentials from this workstation first
(an anonymous fetch + hash check of every suite file), checks the checkpoint in the bucket and the account's job
list, and prints the spec. --submit is the operator's word. Cost at rtx-pro-6000 ($2.75/h): ~6 min ~= $0.28.
"""
import argparse, hashlib, inspect, json, os, pathlib, sys, time, urllib.request
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_grpo_full as R
import eval_model_cli as E
from huggingface_hub import HfApi, Volume, fetch_job_logs, run_job, sync_job_volume, wait_for_job

RES = R.PIPE / "results"

def anonymous(url, timeout=120):
    """A fetch that cannot carry credentials: a fresh opener with no auth handlers and no token anywhere."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}) if False else urllib.request.HTTPHandler(), urllib.request.HTTPSHandler())
    req = urllib.request.Request(url, headers={"User-Agent": "ops-evidence-v1-judge-smoke", "Authorization": ""})
    with opener.open(req, timeout=timeout) as r:
        return r.read()

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-url", required=True, help="public base URL, e.g. https://huggingface.co/datasets/<user>/<repo>/resolve/main/")
    ap.add_argument("--arm", default="tuned=/outputs/checkpoints/grpo-det-smoke-light12-v2/checkpoint-25", help="NAME=<path under /outputs>")
    ap.add_argument("--suites", default="ood120")
    ap.add_argument("--flavor", default="rtx-pro-6000")
    ap.add_argument("--timeout", default="15m")
    ap.add_argument("--submit", action="store_true", help="the operator's word (default: dry)")
    args = ap.parse_args(argv)
    mode = "SUBMIT" if args.submit else "DRY-RUN (nothing submitted)"
    base = args.data_url.rstrip("/") + "/"
    name, model = args.arm.split("=", 1)
    problems = []

    # ---- 1. the public data, proven with zero credentials -----------------------------------------------------------------
    suites = [s for s in E.ALL_SUITES if s[0] in {x.strip() for x in args.suites.split(",")}]
    try:
        hashes = json.loads(anonymous(base + "sha256.json").decode("utf-8"))
        for tag, fn, _ in suites:
            b = anonymous(base + fn)
            got = hashlib.sha256(b).hexdigest()
            rows = sum(1 for l in b.decode("utf-8").splitlines() if l.strip())
            entry = hashes.get(fn)
            exp_sha = entry.get("sha256") if isinstance(entry, dict) else entry
            exp_rows = E.EXPECTED_ROWS[tag]
            ok = (got == exp_sha) and (rows == exp_rows)
            print(f"[public] {fn}: {len(b):,} B, {rows}/{exp_rows} rows, sha256 {'matches' if got == exp_sha else 'MISMATCH'}")
            if not ok:
                problems.append(f"public {fn}: hash or row count differs from the published sha256.json")
    except Exception as ex:
        problems.append(f"public data unreachable anonymously at {base}: {type(ex).__name__}: {ex}")

    # ---- 2. the checkpoint in the bucket, and the account --------------------------------------------------------------------------
    tok = R.load_hf_token()                       # used ONLY for the bucket listing / job submission, never inside the job
    os.environ["HF_TOKEN"] = tok
    api = HfApi(token=tok)
    if model.startswith("/outputs/"):
        files = R.list_bucket_files(api, model.removeprefix("/outputs/").strip("/") + "/")
        shards = [k for k in files if k.startswith("model") and k.endswith(".safetensors")]
        if not shards or "tokenizer.json" not in files or "config.json" not in files:
            problems.append(f"checkpoint incomplete under {model}: {sorted(files)[:6]}")
        else:
            print(f"[checkpoint] {model}: " + ", ".join(f"{k}={v:,}B" for k, v in sorted(files.items()) if not k.startswith('.')))
    act = R.active_jobs(api)
    if act:
        print(f"[account] live jobs: {act}")
        if args.submit:
            problems.append(f"{len(act)} active job(s) already running on account")

    # ---- 3. the spec: no token anywhere inside the job ------------------------------------------------------------------------------
    out_prefix = "eval/judge_smoke/"
    if R.list_bucket_files(api, out_prefix):
        problems.append(f"output dir not empty in bucket ({out_prefix})")
    inner = ("mkdir -p /outputs/eval/judge_smoke\n"
             # variable NAMES only, never values: shows whether the Jobs platform injects any credential into the job at all
             "echo \"JOB_ENV_NAMES: $(env | cut -d= -f1 | sort | tr '\\n' ' ')\"\n"
             "vllm serve {m} --served-model-name {n} --host 127.0.0.1 --port 8000 --dtype bfloat16 --max-model-len 8192 "
             "--gpu-memory-utilization 0.85 --enable-prefix-caching --generation-config vllm > /outputs/eval/judge_smoke/vllm.log 2>&1 &\n"
             "VPID=$!\n"
             "READY=0\n"
             "for i in $(seq 1 120); do\n"
             "  if curl -sf http://127.0.0.1:8000/v1/models >/dev/null; then READY=1; break; fi\n"
             "  if ! kill -0 $VPID 2>/dev/null; then echo VLLM_DIED_EARLY; tail -n 40 /outputs/eval/judge_smoke/vllm.log; exit 11; fi\n"
             "  sleep 3\n"
             "done\n"
             "if [ $READY -ne 1 ]; then echo VLLM_READY_TIMEOUT; tail -n 40 /outputs/eval/judge_smoke/vllm.log; kill $VPID 2>/dev/null || true; exit 12; fi\n"
             "env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HF_API_TOKEN python3 /pipeline/eval_model_cli.py --base-url http://127.0.0.1:8000/v1 "
             "--arm {n}=auto --data-url {b} --data-sha256 {b}sha256.json --suites {s} --settle-s 45 --out-dir /outputs/eval/judge_smoke\n"
             "rc=$?; kill $VPID 2>/dev/null || true; wait $VPID 2>/dev/null || true; echo EVAL_RC=$rc; sleep 45; exit $rc").format(m=model, n=name, b=base, s=args.suites)
    spec = dict(image=R.SERVER_IMAGE, command=["bash", "-lc", inner], flavor=args.flavor, timeout=args.timeout,
                name=f"ops-judge-smoke-{int(time.time()) % 10000}", env={"HF_HOME": "/outputs/hf"},
                volumes=[Volume(type="bucket", source=R.BUCKET, mount_path="/outputs")])
    bad = [k for k in spec if k not in inspect.signature(run_job).parameters]
    assert not bad, f"unknown run_job kwargs: {bad}"
    # No credential may reach the job: not the token's value anywhere in the spec, and no token *key set* in its env.
    # (The command's `env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN` is the judges' condition, not a leak: it unsets them.)
    blob = json.dumps(spec, default=str)
    assert tok not in blob and not any("TOKEN" in k.upper() or "SECRET" in k.upper() for k in spec["env"]), "a credential would reach the job"
    assert "-u HF_TOKEN" in inner and "-u HUGGING_FACE_HUB_TOKEN" in inner, "the eval process must run with the token variables unset"
    print(f"[{mode}] {args.flavor} | timeout {args.timeout} | env keys {sorted(spec['env'])} (no HF_TOKEN) | command:\n  " + inner.replace("\n", "\n  "))
    for p in problems:
        print("  - " + p, file=sys.stderr)
    if problems:
        print(f"[abort] {len(problems)} problem(s); nothing submitted", file=sys.stderr)
        return 2
    if not args.submit:
        print("[dry-run] public data proven anonymously; checkpoint present; no token in the job. --submit runs it.")
        return 0

    # ---- the operator's word --------------------------------------------------------------------------------------------------------------
    stage_dir, n_staged = R.stage_pipeline()
    spec["volumes"] = [sync_job_volume(str(stage_dir), "/pipeline", token=tok), *spec["volumes"]]
    job = run_job(**spec, token=tok)
    print(f"[job] submitted {job.id} ({job.url})", flush=True)
    info = wait_for_job(job_id=job.id, timeout=1200, token=tok)
    stage = R.stage_name(getattr(info.status, "stage", info.status))
    print(f"[job] terminal stage {stage} durations={getattr(info, 'durations', None)}", flush=True)
    raw = "\n".join(fetch_job_logs(job_id=job.id, token=tok)) + "\n"
    (RES / f"judge_smoke_{job.id[:8]}.log").write_text(raw, encoding="utf-8", newline="\n")
    for ln in [l for l in raw.splitlines() if l.strip()][-25:]:
        print("  " + ln[:200])
    fetched = "[data] fetched" in raw and "verified each against the published sha256" in raw
    print(f"[proof] eval process fetched the data anonymously and verified it: {fetched} | EVAL_RC line: {[l for l in raw.splitlines() if 'EVAL_RC' in l][-1:]}")
    env_names = next((l.split("JOB_ENV_NAMES:", 1)[1].split() for l in raw.splitlines() if "JOB_ENV_NAMES:" in l), None)
    cred_like = [n for n in (env_names or []) if any(k in n.upper() for k in ("TOKEN", "SECRET", "PASSW")) or n.upper().endswith("_KEY")]
    print(f"[proof] job environment variable names ({len(env_names or [])}): {env_names} | credential-like: {cred_like or 'none'}")
    return 0 if (stage == "COMPLETED" and fetched) else 3

if __name__ == "__main__":
    sys.exit(main())
