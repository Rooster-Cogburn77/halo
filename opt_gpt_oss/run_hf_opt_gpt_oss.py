#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, subprocess, sys, time
from datetime import datetime, timezone

BASE = "2e91de0e3aab1387d608845ecc3ec119c7924775"
IMG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BUCKET = "RoosterCogburn77/halo-opt-gpt-oss"
FLAVOR = "h200x2"
TM = 210
TS = TM * 60
RID = "opt-gpt-oss-official-2-hf"
OUTP = "results/official_2"
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import budget_guard

def _api():
    from huggingface_hub import HfApi, get_token
    tok = get_token() or os.environ.get("HF_TOKEN")
    if not tok:
        raise SystemExit("ERROR: HF token missing")
    return HfApi(token=tok), tok

def build_bundle(repo: pathlib.Path, st: pathlib.Path) -> tuple[str, pathlib.Path]:
    if subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip():
        raise SystemExit("REFUSING: repo dirty")
    if subprocess.check_output(["git", "-C", str(repo), "diff", "--name-only", BASE, "HEAD", "--", "scripts/benchmarks/reference/"], text=True).strip():
        raise SystemExit("REFUSING: kit modified")
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    b = st / "head.bundle"
    subprocess.check_call(["git", "-C", str(repo), "bundle", "create", str(b), f"{BASE}..HEAD"])
    sh = (st / "official_2_hf.sh").read_text(encoding="utf-8")
    assert f'HEAD_SHA="{sha}"' in sh and "\r" not in sh
    return sha, b

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("OPT_GPT_OSS_REPO", str(pathlib.Path(__file__).resolve().parents[1])))
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--pull", default="")
    a = ap.parse_args()
    if a.status:
        rec = json.loads((HERE / "official_2_hf_launch.json").read_text(encoding="utf-8"))
        api, _ = _api()
        info = api.inspect_job(job_id=rec["job_id"])
        dur = info.durations.running_secs if info.durations else None
        print(json.dumps({"job_id": info.id, "stage": info.status.stage, "running_secs": dur, "url": info.url}, indent=2))
        if info.status.stage in ("COMPLETED", "ERROR", "CANCELED", "DELETED") and dur is not None:
            print("RECONCILED:", json.dumps(budget_guard.release("hf_jobs", RID, actual_wall_s=dur, status=str(info.status.stage).lower())))
        if a.pull:
            p = pathlib.Path(a.pull); p.mkdir(parents=True, exist_ok=True)
            api.sync_bucket(f"hf://buckets/{BUCKET}/{OUTP}", str(p), quiet=False)
        return 0
    st = HERE / "hf_stage" / "opt_gpt_oss"
    sha, b = build_bundle(pathlib.Path(a.repo).resolve(), st)
    wc, hr, aft = budget_guard.preflight_check("hf_jobs", FLAVOR, TS)
    print(f"DRY_PREFLIGHT sha={sha[:12]} bundle_kib={b.stat().st_size/1024:.1f} eff=${hr['effective']:.2f} wc=${wc:.2f} after=${aft:.2f}")
    if not a.go:
        return 0
    from huggingface_hub import Volume
    api, tok = _api()
    for j in api.list_jobs():
        if j.status and j.status.stage in ("SCHEDULING", "RUNNING") and (j.labels or {}).get("name") == "opt-gpt-oss-official-2":
            raise SystemExit(f"REFUSING duplicate: {j.id}")
    api.create_bucket(BUCKET, private=True, exist_ok=True)
    api.sync_bucket(str(st), f"hf://buckets/{BUCKET}/opt_gpt_oss", quiet=False)
    rm = {str(getattr(i, "path", "")).lstrip("/"): int(getattr(i, "size", -1)) for i in api.list_bucket_tree(BUCKET, prefix="opt_gpt_oss", recursive=True) if getattr(i, "type", "") == "file"}
    shas = {}
    for n in ("head.bundle", "official_2_hf.sh", "sync_out.py"):
        fp = st / n
        if rm.get(f"opt_gpt_oss/{n}") != fp.stat().st_size:
            raise RuntimeError(f"Bucket size mismatch {n}")
        shas[n] = hashlib.sha256(fp.read_bytes()).hexdigest()[:16]
    job = api.run_job(image=IMG, command=["bash", "/inputs/opt_gpt_oss/official_2_hf.sh"], env={"OPT_BUCKET": BUCKET, "OPT_OUT_PREFIX": OUTP, "OPT_REPEATS": "3"}, secrets={"HF_TOKEN": tok}, flavor=FLAVOR, timeout=f"{TM}m", labels={"name": "opt-gpt-oss-official-2", "track": "opt-gpt-oss"}, volumes=[Volume(type="bucket", source=BUCKET, mount_path="/inputs", read_only=True)])
    res = budget_guard.reserve("hf_jobs", RID, job_id=job.id, seat="AGY-1", track="opt-gpt-oss", flavor=FLAVOR, timeout_s=TS, notes=f"official_2 {sha[:12]} h200x2 210m")
    time.sleep(8)
    ins = api.inspect_job(job_id=job.id)
    rec = {"job_id": job.id, "url": job.url, "status": ins.status.stage, "flavor": FLAVOR, "timeout": f"{TM}m", "image": IMG, "bucket": BUCKET, "out_prefix": OUTP, "head_sha": sha, "staged_sha256_16": shas, "worst_case_usd": res["entry"]["worst_case_usd"], "headroom_after_usd": res["headroom_after"]["effective"], "launched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    (HERE / "official_2_hf_launch.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("HF_JOB_LAUNCHED:", json.dumps(rec, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
