from __future__ import annotations
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
from huggingface_hub import HfApi, get_token
from huggingface_hub.errors import BucketNotFoundError
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
try:
    import budget_guard
except ModuleNotFoundError:
    class _NoBudgetGuard:
        @staticmethod
        def preflight_check(*a, **kw):
            return (0.0, {'effective': None}, None)
        @staticmethod
        def reserve(*a, **kw):
            return {'unpriced': True}
        @staticmethod
        def release(*a, **kw):
            return {'released': False}
    budget_guard = _NoBudgetGuard()
BASE = "2e91de0e3aab1387d608845ecc3ec119c7924775"
IMAGE, FLAVOR, TIMEOUT_S = "public.ecr.aws/whitecircle/halo:hopper-1.3.0", "h200", 2400
LANES = {
    "opt-nemotron": {
        "repo": Path(__file__).resolve().parents[1],
        "rows": "nemotron-3.5-lightning-data-processing-cpu16,nemotron-3.5-lightning-tokenization-cpu16",
        "bucket": "RoosterCogburn77/halo-opt-nemotron",
        "rid": "opt-nemotron-cpu16-hf",
    },
    "opt-hf": {
        "repo": Path(__file__).resolve().parents[1],
        "rows": "qwen3-4b-tokenization-cpu16,qwen3-4b-data-processing-cpu16",
        "bucket": "RoosterCogburn77/halo-opt-hf",
        "rid": "opt-hf-wave2-cpu16-hf",
    },
}
TERM = {"COMPLETED", "ERROR", "FAILED", "CANCELED", "CANCELLED", "DELETED", "STOPPED"}
def git(repo, *a): return subprocess.check_output(["git", "-C", str(repo), *a], text=True, encoding="utf-8").strip()
def state_file(lane): return HERE / f"last_job_{lane}.json"
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", required=True, choices=sorted(LANES))
    ap.add_argument("cmd", choices=["submit", "status", "pull", "cancel"])
    ap.add_argument("--go", action="store_true")
    args = ap.parse_args()
    cfg, repo = LANES[args.lane], LANES[args.lane]["repo"]
    if args.cmd == "submit":
        head = git(repo, "rev-parse", "HEAD")
        dirty = git(repo, "status", "--porcelain", "-uall")
        kit = git(repo, "diff", "--name-only", BASE, "HEAD", "--", "scripts/benchmarks/reference/")
        if kit: raise SystemExit(f"REFUSED: kit_modified under scripts/benchmarks/reference/: {kit}")
        wc, hr, after = budget_guard.preflight_check("hf_jobs", FLAVOR, TIMEOUT_S)
        raw = (HERE / "job_cpu16_hf.sh").read_bytes()
        if b"\r" in raw: raise SystemExit("REFUSED: CR bytes in job_cpu16_hf.sh")
        spec = {"lane": args.lane, "head": head, "dirty_lines": len(dirty.splitlines()), "rows": cfg["rows"], "bucket": cfg["bucket"], "flavor": FLAVOR, "timeout_s": TIMEOUT_S, "worst_case_usd": wc, "hf_eff_before": hr["effective"], "hf_eff_after": after}
        print(json.dumps(spec, indent=2))
        if not args.go:
            print("DRY_RUN_ONLY (pass --go after committing clean HEAD to submit)")
            return 0
        if dirty: raise SystemExit("REFUSED --go: uncommitted changes in repo")
        api = HfApi(token=get_token())
        for j in api.list_jobs():
            if getattr(getattr(j, "status", None), "stage", "") in ("SCHEDULING", "RUNNING") and (getattr(j, "labels", None) or {}).get("lane") == args.lane:
                raise SystemExit(f"REFUSED: active job {j.id} already running for {args.lane}")
        try: api.bucket_info(cfg["bucket"])
        except BucketNotFoundError: api.create_bucket(cfg["bucket"], private=True)
        pref = f"sweep_{head[:8]}"
        with tempfile.TemporaryDirectory() as td:
            bpath = Path(td) / "repo.bundle"
            subprocess.run(["git", "-C", str(repo), "bundle", "create", str(bpath), "HEAD"], check=True)
            subprocess.run(["git", "-C", str(repo), "bundle", "verify", str(bpath)], check=True)
            api.sync_bucket(td, f"hf://buckets/{cfg['bucket']}/{pref}/inputs", quiet=True)
        job = api.run_job(image=IMAGE, command=["bash", "-lc", raw.decode("utf-8")], flavor=FLAVOR, timeout=TIMEOUT_S, env={"CPU16_BUCKET": cfg["bucket"], "CPU16_ROWS": cfg["rows"], "CPU16_HEAD": head, "CPU16_PREFIX": pref}, secrets={"HF_TOKEN": get_token()}, labels={"lane": args.lane, "head": head[:8]})
        try:
            res = budget_guard.reserve("hf_jobs", cfg["rid"], job_id=job.id, seat="AGY-1", track=args.lane, flavor=FLAVOR, timeout_s=TIMEOUT_S, notes=f"{args.lane} 40m CPU16 sweep {head[:8]}")
        except Exception:
            api.cancel_job(job_id=job.id); raise
        rec = {"job_id": job.id, "url": job.url, "prefix": pref, "head": head, "reservation": res}
        state_file(args.lane).write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rec, indent=2))
        return 0
    rec = json.loads(state_file(args.lane).read_text(encoding="utf-8"))
    api = HfApi(token=get_token())
    if args.cmd == "status":
        info = api.inspect_job(job_id=rec["job_id"])
        st = getattr(getattr(info, "status", None), "stage", "UNKNOWN")
        wall = float(getattr(getattr(info, "durations", None), "running_secs", 0.0) or 0.0)
        rel = budget_guard.release("hf_jobs", cfg["rid"], actual_wall_s=wall, status=st.lower(), notes=f"{args.lane} {rec['job_id']}") if st in TERM else None
        print(json.dumps({"job_id": rec["job_id"], "stage": st, "wall_s": wall, "release": rel}, indent=2))
    elif args.cmd == "cancel":
        api.cancel_job(job_id=rec["job_id"])
        info = api.inspect_job(job_id=rec["job_id"])
        wall = float(getattr(getattr(info, "durations", None), "running_secs", 0.0) or 0.0)
        print(json.dumps(budget_guard.release("hf_jobs", cfg["rid"], actual_wall_s=wall, status="canceled", notes="manual cancel"), indent=2))
    elif args.cmd == "pull":
        out = HERE / "results" / args.lane / rec["prefix"]
        out.mkdir(parents=True, exist_ok=True)
        api.sync_bucket(f"hf://buckets/{cfg['bucket']}/{rec['prefix']}", str(out), quiet=True)
        print(f"PULLED {out}")
    return 0
if __name__ == "__main__": raise SystemExit(main())
