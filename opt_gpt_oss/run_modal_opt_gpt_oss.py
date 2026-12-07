#!/usr/bin/env python3
"""Official Modal 2x H200 Sandbox runner for opt-gpt-oss (compare.py run + report + cold measure)."""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

BASE_COMMIT = "2e91de0e3aab1387d608845ecc3ec119c7924775"
ROW = "gpt-oss-20b-sft-ep2"
MEASURE_POINT = "8192x1"
UPSTREAM_REPO_URL = "https://github.com/whitecircle/halo.git"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
APP_NAME = "halo-opt-gpt-oss"
VOL_NAME = "halo-opt-gpt-oss-cache"
MOUNT = "/vol"
GPU = "H200:2"
VCPUS = 16
MEMORY_MIB = 131072
TIMEOUT_S = 14400
PULL_FILTER = r"\( -name 'result.json' -o -name 'launch.json' -o -name 'recording.json' \) -size -4M"


def _log(msg: str, *, err: bool = False) -> None:
    stream = sys.stderr if err else sys.stdout
    stream.write(msg + "\n")
    stream.flush()


def assert_clean_and_kit_untouched(repo: pathlib.Path) -> str:
    dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
    if dirty:
        raise SystemExit(f"REFUSING: uncommitted changes in {repo}:\n{dirty}")
    kit_diff = subprocess.check_output(
        ["git", "-C", str(repo), "diff", "--name-only", BASE_COMMIT, "HEAD", "--", "scripts/benchmarks/reference/"],
        text=True,
    ).strip()
    if kit_diff:
        raise SystemExit(f"REFUSING: reference kit modified:\n{kit_diff}")
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def build_bundle(repo: pathlib.Path, out_path: pathlib.Path) -> str:
    head_sha = assert_clean_and_kit_untouched(repo)
    subprocess.check_call(["git", "-C", str(repo), "bundle", "create", str(out_path), f"{BASE_COMMIT}..HEAD"])
    return head_sha


def exec_stream(sbx, cmd: str, *, timeout: int, log_path: pathlib.Path) -> tuple[int, str]:
    proc = sbx.exec("bash", "-lc", cmd, timeout=timeout, text=True)
    err_chunks: list[str] = []
    t_err = threading.Thread(target=lambda: err_chunks.append(proc.stderr.read()), daemon=True)
    t_err.start()
    out_lines: list[str] = []
    with log_path.open("w", encoding="utf-8", newline="\n") as lf:
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            out_lines.append(line)
            if not line.startswith("[hb ") or len(out_lines) % 15 == 0:
                sys.stdout.write(line)
                sys.stdout.flush()
        t_err.join()
        rc = proc.wait()
        err = "".join(err_chunks)
        lf.write(f"\n=== RC={rc} ===\n=== STDERR ===\n{err}\n")
    return rc, "".join(out_lines)


def exec_bytes(sbx, cmd: str, *, timeout: int = 300) -> tuple[bytes, int]:
    proc = sbx.exec("bash", "-lc", cmd, timeout=timeout, text=False)
    blob = proc.stdout.read()
    _ = proc.stderr.read()
    return blob, proc.wait()


def summarize_result(data: dict, head_sha: str) -> str:
    verdict = data.get("verdict") or {}
    lines = [
        f"[accept] {ROW}: gain {verdict.get('gain')} | outside_noise {verdict.get('points_outside_noise')}/{verdict.get('points_measured')} | head_only {verdict.get('points_fit_on_head_only')} | pass {verdict.get('pass')} | failed {verdict.get('failed')}",
        f"[accept] head {data.get('head_commit')} modified={(data.get('head') or {}).get('modified')} | kit_modified {data.get('kit_modified')} | changed_during_run {data.get('head_changed_during_run')} | gpu {data.get('gpu_name')} x{data.get('world_size')} | wall_s {data.get('wall_seconds')}",
    ]
    for pt in data.get("points") or []:
        checks = {k: (v or {}).get("pass") for k, v in (pt.get("checks") or {}).items()}
        lines.append(
            f"  point {pt.get('point')}: base_fits={pt.get('base_fits')} head_fits={pt.get('head_fits')} "
            f"base={pt.get('base_rate')} head={pt.get('head_rate')} speedup={pt.get('speedup')} checks={checks}"
        )
    ok = (
        verdict.get("pass") is True
        and data.get("kit_modified") is False
        and data.get("head_changed_during_run") is False
        and data.get("head_commit") == head_sha
        and (data.get("head") or {}).get("modified") is False
    )
    lines.append(f"[accept] {ROW}: {'PASS' if ok else 'FAIL'}")
    return "\n".join(lines)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Run official 2x H200 Modal compare + cold measure for opt-gpt-oss.")
    ap.add_argument("--repo", default=os.environ.get("OPT_GPT_OSS_REPO", str(pathlib.Path(__file__).resolve().parents[1])))
    ap.add_argument("--out-dir", default=os.environ.get("OPT_GPT_OSS_OUT_DIR", str(pathlib.Path(__file__).resolve().parent / "results" / "official_1")))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--skip-measure", action="store_true")
    ap.add_argument("--remote-tag", default="", help="Remote results subdir suffix (defaults to out-dir basename).")
    ap.add_argument("--go", action="store_true", help="Launch Modal Sandbox (default is dry-run).")
    args = ap.parse_args()

    repo = pathlib.Path(args.repo).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()
    remote_results_dir = f"results_{args.remote_tag or out_dir.name}"
    with tempfile.TemporaryDirectory(prefix="opt_gpt_oss_bundle_") as td:
        bundle = pathlib.Path(td) / "head.bundle"
        head_sha = build_bundle(repo, bundle)
        _log(f"Repo:     {repo}")
        _log(f"Out dir:  {out_dir}")
        _log(f"Base SHA: {BASE_COMMIT}")
        _log(f"Head SHA: {head_sha} (bundle {bundle.stat().st_size / 1024.0:.1f} KiB)")
        _log(f"Hardware: {GPU}, {VCPUS} vCPU, {MEMORY_MIB // 1024} GiB, timeout={TIMEOUT_S}s, vol={VOL_NAME}")
        if not args.go:
            _log("DRY RUN ONLY (pass --go after explicit authorization).")
            return 0

        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
        import budget_guard
        budget_guard.preflight_check("modal", GPU, TIMEOUT_S)
        import modal

        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True, version=2)
        image = modal.Image.from_registry(HALO_IMAGE).entrypoint([]).add_local_file(bundle, "/tmp/head.bundle")
        secrets = []
        try:
            sec = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])
            sec.hydrate()
            secrets = [sec]
            _log("HF secret: attached (huggingface-secret)")
        except Exception as exc:
            _log(f"HF secret: public access ({type(exc).__name__})")

        app = modal.App.lookup(APP_NAME, create_if_missing=True)
        began = time.time()
        _log(f"[modal] creating {GPU} sandbox for HEAD {head_sha[:12]}...")
        sbx = modal.Sandbox.create(
            "sleep",
            "infinity",
            app=app,
            image=image,
            gpu=GPU,
            cpu=VCPUS,
            memory=MEMORY_MIB,
            timeout=TIMEOUT_S,
            volumes={MOUNT: vol},
            secrets=secrets,
            workdir="/",
        )
        run_rc = 1
        measure_rc = 0
        try:
            setup_cmd = f"""set -euo pipefail
export NVIDIA_VISIBLE_DEVICES=all PYTHONUNBUFFERED=1
sysctl -w net.ipv4.ip_local_port_range="32768 60999" 2>/dev/null || true
export HF_HOME={MOUNT}/hf_cache HALO_DATA_ROOT={MOUNT}/halo_data TRITON_CACHE_DIR={MOUNT}/triton_cache TORCHINDUCTOR_CACHE_DIR={MOUNT}/inductor_cache
mkdir -p "$HF_HOME" "$HALO_DATA_ROOT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" {MOUNT}/refroot/{remote_results_dir}/{ROW}
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
df -h / {MOUNT}
if [ ! -d {MOUNT}/repo.git ]; then
  git clone --bare --branch competition {UPSTREAM_REPO_URL} {MOUNT}/repo.git
fi
if ! git --git-dir={MOUNT}/repo.git cat-file -e {BASE_COMMIT}^{{commit}} 2>/dev/null; then
  git --git-dir={MOUNT}/repo.git fetch origin competition:competition || git --git-dir={MOUNT}/repo.git fetch --all
fi
rm -rf /work/halo /work/base
mkdir -p /work
git clone --no-hardlinks {MOUNT}/repo.git /work/halo
cd /work/halo
git config core.autocrlf false
git config core.fileMode false
git fetch /tmp/head.bundle HEAD
git checkout --detach {head_sha}
git checkout -b opt-gpt-oss
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/work/halo
ruff check --cache-dir /tmp/ruff_cache halo/kernels/moe_expert_bias.py tests/cpu/kernels/test_moe_expert_bias_cpu.py
ruff format --check --cache-dir /tmp/ruff_cache halo/kernels/moe_expert_bias.py tests/cpu/kernels/test_moe_expert_bias_cpu.py
pytest -o cache_dir=/tmp/pytest_cache tests/cpu/kernels/test_moe_expert_bias_cpu.py -v
echo "PREFLIGHT_HEAD=$(git rev-parse HEAD)"
echo "PREFLIGHT_DIRTY=$(git status --porcelain | wc -l)"
"""
            prc, pout = exec_stream(sbx, setup_cmd, timeout=600, log_path=out_dir / f"preflight_{stamp}.log")
            if prc != 0 or f"PREFLIGHT_HEAD={head_sha}" not in pout or "PREFLIGHT_DIRTY=0" not in pout:
                raise RuntimeError(f"Preflight failed rc={prc}")

            compare_cmd = f"""set -euo pipefail
cd /work/halo
export NVIDIA_VISIBLE_DEVICES=all PYTHONPATH=/work/halo PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME={MOUNT}/hf_cache HALO_DATA_ROOT={MOUNT}/halo_data TRITON_CACHE_DIR={MOUNT}/triton_cache TORCHINDUCTOR_CACHE_DIR={MOUNT}/inductor_cache
(while sleep 30; do echo "[hb $(date +%H:%M:%S)]"; done) & HB=$!
trap "kill $HB 2>/dev/null || true" EXIT
RUN_RC=0
python3 scripts/benchmarks/reference/compare.py run {ROW} --base {BASE_COMMIT} --repeats {args.repeats} --root {MOUNT}/refroot --out {MOUNT}/refroot/{remote_results_dir}/{ROW} || RUN_RC=$?
kill $HB 2>/dev/null || true; wait $HB 2>/dev/null || true
echo "=== COMPARE_REPORT (run_rc=$RUN_RC) ==="
python3 scripts/benchmarks/reference/compare.py report {MOUNT}/refroot/{remote_results_dir}/{ROW} | tee {MOUNT}/refroot/{remote_results_dir}/{ROW}/REPORT.txt || true
sync
exit $RUN_RC
"""
            _log(f"[compare.py run] launching {ROW} (repeats={args.repeats}, base={BASE_COMMIT[:12]}, head={head_sha[:12]})...")
            run_rc, _ = exec_stream(sbx, compare_cmd, timeout=11400, log_path=out_dir / f"full_compare_{stamp}.log")

            # Pull results immediately so full-compare artifacts are banked on disk before cold measure
            blob, trc = exec_bytes(
                sbx,
                f"cd {MOUNT}/refroot/{remote_results_dir} && find {ROW} -type f \\( -name 'result.json' -o -name 'REPORT.txt' -o -name 'launch.json' -o -name 'recording.json' \\) -size -4M -print0 | tar -cf - --null -T -",
                timeout=300,
            )
            if trc == 0 and blob:
                with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
                    archive.extractall(out_dir, filter="data")
                _log(f"[pull] extracted {len(blob) / 1024.0:.1f} KiB into {out_dir}")

            if not args.skip_measure:
                measure_cmd = f"""set -euo pipefail
export NVIDIA_VISIBLE_DEVICES=all PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
rm -rf /work/base
git clone --no-hardlinks {MOUNT}/repo.git /work/base
git -C /work/base config core.autocrlf false
git -C /work/base config core.fileMode false
git -C /work/base checkout --detach {BASE_COMMIT}
(while sleep 30; do echo "[hb $(date +%H:%M:%S)]"; done) & HB=$!
trap "kill $HB 2>/dev/null || true" EXIT
run_cold() {{
  local side="$1" tree="$2"
  local root="/tmp/cold_${{side}}_root" hf="/tmp/cold_${{side}}_hf"
  rm -rf "$root" "$hf"
  mkdir -p "$root" "$hf"
  echo "=== COLD MEASURE side=$side point={MEASURE_POINT} ==="
  local t0 t1 mrc=0
  t0=$(date +%s)
  (cd "$tree" && HF_HOME="$hf" HALO_DATA_ROOT="$root/halo_data" TRITON_CACHE_DIR="$root/triton" TORCHINDUCTOR_CACHE_DIR="$root/inductor" PYTHONPATH="$tree" \
    python3 scripts/benchmarks/reference/compare.py measure {ROW} --point {MEASURE_POINT} --root "$root") || mrc=$?
  t1=$(date +%s)
  echo "COLD_MEASURE_DONE side=$side rc=$mrc wall_s=$((t1 - t0))"
  rm -rf "$root" "$hf"
  return $mrc
}}
run_cold head /work/halo
run_cold base /work/base
"""
                _log(f"[compare.py measure] launching cold {MEASURE_POINT} head + base...")
                measure_rc, mout = exec_stream(sbx, measure_cmd, timeout=2400, log_path=out_dir / f"measure_{stamp}.log")
                mlines = [ln for ln in mout.splitlines() if ln.startswith(("=== COLD MEASURE", "COLD_MEASURE_DONE", "REFERENCE_RESULT"))]
                (out_dir / "MEASURE.txt").write_text("\n".join(mlines) + "\n", encoding="utf-8", newline="\n")
        finally:
            sbx.terminate()

        wall_s = time.time() - began
        (out_dir / "SANDBOX.txt").write_text(
            f"sandbox_seconds={wall_s:.0f} ({wall_s / 60.0:.1f} min) gpu={GPU} vcpus={VCPUS} mem_gib={MEMORY_MIB // 1024} run_rc={run_rc} measure_rc={measure_rc}\n",
            encoding="utf-8",
            newline="\n",
        )
        rj = out_dir / ROW / "result.json"
        if rj.is_file():
            summary = summarize_result(json.loads(rj.read_text(encoding="utf-8")), head_sha)
            (out_dir / "SUMMARY.txt").write_text(summary + "\n", encoding="utf-8", newline="\n")
            _log("[SUMMARY]\n" + summary)
        _log(f"[DONE] wall={wall_s / 60.0:.1f} min run_rc={run_rc} measure_rc={measure_rc}")
        return 0 if (run_rc == 0 and measure_rc == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())