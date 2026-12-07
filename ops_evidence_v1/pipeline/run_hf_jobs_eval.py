"""run_hf_jobs_eval.py — Base vs SFT evaluation on HF Jobs, 1x rtx-pro-6000.

Why this lane exists (GLM, 2026-12-01): `RTX 6000 PRO` is in the manifest's `run.hardware` enum and is the
cheapest listed type ($2.75/h); `L4` and `A100` are not listed, so Colab numbers are for decisions only and
every reported number must come from a listed type. The SFT checkpoint is bucket-mounted, so no token is
passed to any job. Two detached jobs on the Halo vLLM image, each: serve the model, run the eval_ops.py
suites, write a byte+sha256 MANIFEST.json to the bucket. Locally: wait, require COMPLETED, download every
manifest file with `hf buckets cp`, verify bytes + sha256, then paired-compare base vs sft per suite.

Usage (from ops_evidence_v1):
    python3 pipeline/run_hf_jobs_eval.py [--arms base,sft] [--flavor rtx-pro-6000]
Exit codes: 0 all verified; 2 any job not COMPLETED or any file mismatch (nothing is deleted; the bucket
keeps every run under /eval_out/<arm>/).
"""
import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
import time
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from huggingface_hub import Volume, fetch_job_logs, run_job, sync_job_volume, wait_for_job

ROOT = pathlib.Path(__file__).resolve().parent.parent          # ...\\halo-competition
PIPELINE = ROOT / "pipeline"
RES = PIPELINE / "results" / "hf_jobs_eval"
HF_EXE = pathlib.Path(sys.executable).with_name("hf.exe")
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
BUCKET = "RoosterCogburn77/halo-runs"                            # private bucket; mounted at /outputs
ARMS = {
    "base": "Qwen/Qwen3-4B-Instruct-2507",
    "sft": "/outputs/checkpoints/sft-qwen3-4b-ops-v1",
}
SUITES = ["eval_id_120", "eval_ood_120", "eval_real_wsl_30", "eval_counterfactual_40pairs", "eval_perturbed_60", "eval_canary_100"]


def hf(*args):
    return subprocess.run([str(HF_EXE), *args], capture_output=True, text=True)


def run_arm(arm: str, model: str, flavor: str) -> str:
    pipeline_vol = sync_job_volume(str(PIPELINE), "/pipeline")            # read-only by default
    bucket_vol = Volume(type="bucket", source=BUCKET, mount_path="/outputs")
    job = run_job(
        image=IMAGE,
        command=["bash", "/pipeline/remote_eval_jobs_driver.sh", arm, model],
        flavor=flavor,
        timeout="1h",
        name=f"ops-eval-{arm}",
        volumes=[pipeline_vol, bucket_vol],
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "VLLM_LOGGING_LEVEL": "WARNING"},
    )
    print(f"[jobs] {arm}: submitted {job.id} ({job.url})", flush=True)
    return job.id


def wait_job(job_id: str) -> str:
    info = wait_for_job(job_id=job_id, timeout=3900)
    stage = getattr(info.status, "stage", str(info.status))
    print(f"[jobs] {job_id}: {stage} (msg={getattr(info.status, 'message', None)})", flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    try:
        lines = list(fetch_job_logs(job_id=job_id))
        log_p = RES / f"{job_id}.log"
        log_p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print(f"[jobs] log saved: {log_p} ({log_p.stat().st_size} B, sha256 {hashlib.sha256(log_p.read_bytes()).hexdigest()[:16]})", flush=True)
        print("=== JOB LOG TAIL (last 25 lines) ===", flush=True)
        for ln in lines[-25:]:
            print(ln, flush=True)
    except Exception as e:  # the log is diagnostics, not proof; the manifest is the proof
        print(f"[jobs] log fetch failed for {job_id}: {e}", file=sys.stderr)
    return stage


def collect(arm: str) -> dict:
    """Download MANIFEST.json, then every listed file, loudly; verify bytes + sha256. Returns the manifest."""
    local = RES / arm
    local.mkdir(parents=True, exist_ok=True)
    remote = f"hf://buckets/{BUCKET}/eval_out/{arm}"
    r = hf("buckets", "cp", f"{remote}/MANIFEST.json", str(local / "MANIFEST.json"))
    if r.returncode != 0:
        print(f"[collect] {arm}: MANIFEST download FAILED\n{r.stdout}\n{r.stderr}", file=sys.stderr)
        return {}
    manifest = json.loads((local / "MANIFEST.json").read_text(encoding="utf-8"))
    bad = []
    for name, meta in sorted(manifest.items()):
        dst = local / name
        r = hf("buckets", "cp", f"{remote}/{name}", str(dst))
        if r.returncode != 0:
            print(f"[download] FAILED {name}\n{r.stderr}", file=sys.stderr); bad.append(name); continue
        b = dst.read_bytes()
        ok = len(b) == meta["bytes"] and hashlib.sha256(b).hexdigest() == meta["sha256"]
        print(f"[verify] {'OK  ' if ok else 'BAD '} {len(b):>9} B  {name}", flush=True)
        if not ok:
            bad.append(name)
    print(f"[collect] {arm}: {len(manifest) - len(bad)}/{len(manifest)} files verified byte+sha256", flush=True)
    if bad:
        print(f"[collect] {arm}: MISMATCH {bad}", file=sys.stderr)
    (local / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {} if bad else manifest


def compare_all():
    sys.path.insert(0, str(PIPELINE))
    import eval_ops  # noqa: E402
    out = {}
    for s in SUITES:
        for suffix in (["t07_3seed", "t00_greedy"] if s != "eval_canary_100" else ["t00"]):
            a = RES / "base" / f"base_{s}_{suffix}_rows.jsonl"
            b = RES / "sft" / f"sft_{s}_{suffix}_rows.jsonl"
            if a.exists() and b.exists():
                cmp = eval_ops.compare_runs(str(a), str(b))
                out[f"{s}_{suffix}"] = cmp
                print(f"[compare] {s} {suffix}: base={cmp['mean_a']} sft={cmp['mean_b']} delta={cmp['delta']} "
                      f"CI95=[{cmp['ci95_lo']},{cmp['ci95_hi']}] sig={cmp['significant']} regressions={cmp['regression_count']}", flush=True)
    (RES / "compare_base_vs_sft.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="base,sft")
    ap.add_argument("--flavor", default="rtx-pro-6000")
    ap.add_argument("--collect-only", action="store_true", help="skip submission; download+verify existing outputs")
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    RES.mkdir(parents=True, exist_ok=True)

    if not args.collect_only:
        for arm in arms:
            job_id = run_arm(arm, ARMS[arm], args.flavor)
            stage = wait_job(job_id)
            if stage != "COMPLETED":
                print(f"[jobs] {arm}: job {job_id} ended {stage} — not collecting as done; outputs stay in the bucket", file=sys.stderr)
                (RES / f"{arm}_FAILED.txt").write_text(f"job {job_id} stage {stage}\n")
                sys.exit(2)

    ok = True
    for arm in arms:
        if not collect(arm):
            ok = False
    if not ok:
        print("[run] VERIFICATION INCOMPLETE — nothing deleted; outputs remain under the bucket /eval_out/", file=sys.stderr)
        sys.exit(2)
    if "base" in arms and "sft" in arms:
        compare_all()
    print(f"[run] ALL VERIFIED under {RES}", flush=True)


if __name__ == "__main__":
    main()
